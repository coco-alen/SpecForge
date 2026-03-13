"""OnlineDFlashLoRAInjectModel: training wrapper for DFlash LoRA with direct layer injection.

This module implements training logic where:
1. Target model generates hidden states at each layer
2. Draft model (same structure + LoRA) receives these hidden states layer-by-layer
3. No feature extraction layers (fc + hidden_norm) - direct injection
4. Draft model learns to generate blocks based on injected context
"""

from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from specforge.modeling.draft.dflash_lora_inject import DFlashLoRAInjectDraftModel
from specforge.modeling.target.dflash_target_model import DFlashTargetModel

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False
    BlockMask = None
    create_block_mask = None


class OnlineDFlashLoRAInjectModel(nn.Module):
    """
    Training wrapper for DFlash LoRA with direct layer injection.

    Key differences from OnlineDFlashLoRAModel:
    - Uses target model to extract hidden states at each layer
    - Injects these hidden states directly into draft model layers
    - No feature extraction (fc + hidden_norm)
    - Draft model structure matches target model exactly

    Training flow:
    1. Target model forward pass -> extract layer hidden states
    2. Draft model forward with injection -> predict block tokens
    3. Compute loss on predicted tokens
    """

    def __init__(
        self,
        draft_model: DFlashLoRAInjectDraftModel,
        target_model: DFlashTargetModel,
        block_size: int,
        mask_token_id: int,
        loss_decay_gamma: Optional[float] = None,
        attention_backend: str = "flex_attention",
        lm_head_chunk_size: int = 0,
        random_anchor: bool = False,
        num_anchors: int = 512,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.target_model = target_model
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.loss_decay_gamma = loss_decay_gamma
        self.attention_backend = attention_backend
        self.lm_head_chunk_size = lm_head_chunk_size
        self.random_anchor = random_anchor
        self.num_anchors = num_anchors

        # Cache for attention masks
        self._cached_block_mask: Optional["BlockMask"] = None
        self._cached_seq_len: Optional[int] = None
        self._cached_context_len: Optional[int] = None
        self._cached_bsz: Optional[int] = None

        self._cached_additive_mask: Optional[torch.Tensor] = None
        self._cached_additive_seq_len: Optional[int] = None
        self._cached_additive_context_len: Optional[int] = None
        self._cached_additive_bsz: Optional[int] = None

    def prepare_noise_input(
        self,
        input_ids: torch.Tensor,
        context_len: int = 0,
        block_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replace block tokens with MASK, keeping only anchors."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if block_ids is not None:
            # Random anchor mode
            is_block_start = torch.ones(bsz, seq_len, dtype=torch.bool, device=device)
            is_block_start[:, 1:] = block_ids[:, 1:] != block_ids[:, :-1]
            noise_input_ids = torch.full_like(input_ids, self.mask_token_id)
            anchor_mask = is_block_start & (block_ids >= 0)
            noise_input_ids[anchor_mask] = input_ids[anchor_mask]
            return noise_input_ids

        # Fixed block mode
        noise_input_ids = input_ids.clone()
        block_part = noise_input_ids[:, context_len:]
        block_seq_len = block_part.shape[1]

        positions = torch.arange(block_seq_len, device=device)
        is_block_start = (positions % self.block_size) == 0
        mask = ~is_block_start.unsqueeze(0).expand(bsz, -1)
        block_part[mask] = self.mask_token_id
        noise_input_ids[:, context_len:] = block_part

        return noise_input_ids

    def _get_or_create_block_mask(
        self,
        bsz: int,
        seq_len: int,
        context_len: int,
        device: torch.device,
    ) -> "BlockMask":
        """Create BlockMask for DFlash attention pattern."""
        if (
            self._cached_block_mask is not None
            and self._cached_seq_len == seq_len
            and self._cached_context_len == context_len
            and self._cached_bsz == bsz
        ):
            return self._cached_block_mask

        block_size = self.block_size
        _context_len = context_len

        def dflash_mask_fn(b, h, q_idx, kv_idx):
            # Context query: causal
            is_q_ctx = q_idx < _context_len
            ctx_visible = is_q_ctx & (kv_idx <= q_idx)

            # Block query: attend to all context + same block
            is_q_block = q_idx >= _context_len
            is_k_ctx = kv_idx < _context_len
            q_block_id = (q_idx - _context_len) // block_size
            k_block_id = (kv_idx - _context_len) // block_size

            block_attend_ctx = is_q_block & is_k_ctx
            block_attend_same = is_q_block & (~is_k_ctx) & (q_block_id == k_block_id)
            block_visible = block_attend_ctx | block_attend_same

            return ctx_visible | block_visible

        block_mask = create_block_mask(
            dflash_mask_fn,
            B=bsz,
            H=1,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )

        self._cached_block_mask = block_mask
        self._cached_seq_len = seq_len
        self._cached_context_len = context_len
        self._cached_bsz = bsz

        return block_mask

    def build_dflash_full_attn_mask_fast(
        self,
        seq_len: int,
        context_len: int,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build 4D additive attention mask."""
        if (
            self._cached_additive_mask is not None
            and self._cached_additive_seq_len == seq_len
            and self._cached_additive_context_len == context_len
            and self._cached_additive_bsz == bsz
        ):
            return self._cached_additive_mask

        NEG_INF = torch.finfo(dtype).min
        positions = torch.arange(seq_len, device=device)

        block_ids = torch.full((seq_len,), -1, dtype=torch.long, device=device)
        block_seq = positions[context_len:]
        block_ids[context_len:] = block_seq // self.block_size

        q_ids = block_ids.unsqueeze(1)
        k_ids = block_ids.unsqueeze(0)
        q_pos = positions.unsqueeze(1)
        k_pos = positions.unsqueeze(0)

        is_q_context = q_ids < 0
        is_k_context = k_ids < 0

        ctx_q_visible = is_q_context & (k_pos <= q_pos)
        block_q_attend_ctx = (~is_q_context) & is_k_context
        block_q_attend_same = (~is_q_context) & (~is_k_context) & (q_ids == k_ids)
        block_q_visible = block_q_attend_ctx | block_q_attend_same

        visible = ctx_q_visible | block_q_visible

        mask = torch.full((seq_len, seq_len), NEG_INF, device=device, dtype=dtype)
        mask[visible] = 0.0

        result = mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)
        self._cached_additive_mask = result
        self._cached_additive_seq_len = seq_len
        self._cached_additive_context_len = context_len
        self._cached_additive_bsz = bsz
        return result

    def _compute_loss_weights(
        self,
        seq_len: int,
        context_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Loss weights: 0 for context and anchors, 1 (or decay) for block non-anchors."""
        weights = torch.zeros(seq_len, device=device)
        block_seq_len = seq_len - context_len
        positions = torch.arange(block_seq_len, device=device)
        pos_in_block = positions % self.block_size
        is_anchor = pos_in_block == 0

        if self.loss_decay_gamma is not None:
            decay = torch.exp(-(pos_in_block.float() - 1.0) / self.loss_decay_gamma)
            block_weights = (~is_anchor).float() * decay
        else:
            block_weights = (~is_anchor).float()

        weights[context_len:] = block_weights
        return weights

    def _full_lm_loss(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        combined_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute loss and accuracy from logits."""
        with torch.no_grad():
            preds = logits.argmax(dim=-1)

        logits_flat = logits.reshape(-1, logits.size(-1))
        labels_flat = input_ids.reshape(-1)
        weights_flat = combined_mask.reshape(-1)

        active = weights_flat > 1e-6
        if not active.any():
            loss = logits_flat.sum() * 0.0
        elif self.loss_decay_gamma is not None:
            per_token_loss = F.cross_entropy(logits_flat[active], labels_flat[active], reduction="none")
            loss = (per_token_loss * weights_flat[active]).sum() / weights_flat[active].sum().clamp_min(1e-8)
        else:
            loss = F.cross_entropy(logits_flat[active], labels_flat[active])

        return loss, preds

    def _compute_accuracy(
        self,
        preds: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        context_len: int,
        effective_block_len: int,
    ) -> torch.Tensor:
        """Block-wise acceptance rate."""
        bsz = input_ids.shape[0]
        bs = self.block_size
        n_blocks = effective_block_len // bs

        if n_blocks == 0:
            return torch.tensor(0.0, device=input_ids.device)

        block_preds = preds[:, context_len:context_len + effective_block_len]
        block_labels = input_ids[:, context_len:context_len + effective_block_len]
        block_loss_mask = loss_mask[:, context_len:context_len + effective_block_len]

        correct = (block_preds == block_labels).float()

        try:
            correct_blocks = correct.reshape(bsz, n_blocks, bs)
            mask_blocks = block_loss_mask.reshape(bsz, n_blocks, bs)

            correct_pred = correct_blocks[:, :, 1:]
            mask_pred = mask_blocks[:, :, 1:]

            block_valid = (mask_pred.sum(dim=2) == (bs - 1)).float()
            cumulative = (correct_pred * mask_pred).cumprod(dim=2)
            accept_len = cumulative.sum(dim=2)
            accept_len = (accept_len * block_valid).sum(dim=1)
            total = block_valid.sum().clamp_min(1)
            accuracy = accept_len.sum() / total / (bs - 1)
        except Exception:
            valid = (loss_mask > 0.5).reshape(-1)
            correct_flat = correct.reshape(-1)
            accuracy = correct_flat[valid].mean() if valid.any() else torch.tensor(0.0, device=input_ids.device)

        return accuracy

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        context_len: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for training with layer injection.

        Args:
            input_ids: [bsz, seq_len] - original token ids
            attention_mask: [bsz, seq_len] - padding mask
            loss_mask: [bsz, seq_len] - which positions to compute loss on
            context_len: number of context tokens before blocks

        Returns:
            loss: scalar
            accuracy: scalar (block-wise acceptance rate)
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Align to block boundary
        block_seq_len = seq_len - context_len
        n_blocks = block_seq_len // self.block_size
        effective_block_len = n_blocks * self.block_size
        effective_len = context_len + effective_block_len

        input_ids = input_ids[:, :effective_len]
        attention_mask = attention_mask[:, :effective_len]
        loss_mask = loss_mask[:, :effective_len]

        # Step 1: Extract hidden states from target model
        with torch.no_grad():
            target_output = self.target_model.generate_dflash_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
                return_layer_hidden_states=True,
            )
            target_layer_hidden_states = target_output.layer_hidden_states

        # Step 2: Prepare noisy input for draft model
        noise_input_ids = self.prepare_noise_input(input_ids, context_len)

        # Step 3: Build DFlash attention mask
        use_flex = (
            self.attention_backend == "flex_attention"
            and FLEX_ATTENTION_AVAILABLE
            and create_block_mask is not None
        )

        if use_flex:
            dflash_mask = self._get_or_create_block_mask(
                bsz=bsz,
                seq_len=effective_len,
                context_len=context_len,
                device=device,
            )
        else:
            dflash_mask = self.build_dflash_full_attn_mask_fast(
                seq_len=effective_len,
                context_len=context_len,
                bsz=bsz,
                device=device,
                dtype=torch.bfloat16,
            )

        # Step 4: Position ids
        position_ids = torch.arange(effective_len, device=device).unsqueeze(0).expand(bsz, -1)

        # Step 5: Forward draft model with injection
        logits = self.draft_model(
            input_ids=noise_input_ids,
            attention_mask=dflash_mask,
            target_hidden_states=target_layer_hidden_states,
            position_ids=position_ids,
            use_cache=False,
            output_hidden_states=False,
        )

        # Step 6: Compute loss
        dflash_weights = self._compute_loss_weights(effective_len, context_len, device)
        combined_mask = loss_mask * dflash_weights.unsqueeze(0)

        loss, preds = self._full_lm_loss(logits, input_ids, combined_mask)

        # Step 7: Compute accuracy
        with torch.no_grad():
            accuracy = self._compute_accuracy(preds, input_ids, loss_mask, context_len, effective_block_len)

        return loss, accuracy
