"""OnlineDFlashLoRAModel: training wrapper for DFlash LoRA (Qwen3-8B + LoRA)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from specforge.modeling.draft.dflash_lora import DFlashLoRADraftModel

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False
    BlockMask = None
    create_block_mask = None


class OnlineDFlashLoRAModel(nn.Module):
    """
    Training wrapper for DFlash LoRA.

    Unlike OnlineDFlashModel (which uses a separate small draft model + frozen target
    hidden states), this wrapper uses the full Qwen3-8B with LoRA adapters directly.
    No external hidden states are needed — the model uses its own representations.

    Training objective (1-step block diffusion):
      Given: context tokens x_{<t} (real) + block anchor x_t (real) + noisy x_{t+1:t+L} (MASK)
      Predict: all x_{t+1:t+L} in one forward pass
      Loss: CE on non-anchor block positions, weighted by loss_mask
    """

    def __init__(
        self,
        draft_model: DFlashLoRADraftModel,
        block_size: int,
        mask_token_id: int,
        loss_decay_gamma: Optional[float] = None,
        attention_backend: str = "flex_attention",
        lm_head_chunk_size: int = 0,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.loss_decay_gamma = loss_decay_gamma
        self.attention_backend = attention_backend
        self.lm_head_chunk_size = lm_head_chunk_size

        # BlockMask cache (avoids re-creating when seq_len/context_len/bsz unchanged)
        self._cached_block_mask: Optional["BlockMask"] = None
        self._cached_seq_len: Optional[int] = None
        self._cached_context_len: Optional[int] = None
        self._cached_bsz: Optional[int] = None

    def prepare_noise_input(self, input_ids: torch.Tensor, context_len: int) -> torch.Tensor:
        """
        Replace block tokens with MASK, keeping only the anchor (first token of each block).

        The sequence is split into:
          - context: input_ids[:, :context_len] — kept as-is
          - blocks: input_ids[:, context_len:] — first token of each block kept, rest → MASK

        Args:
            input_ids: [bsz, seq_len]
            context_len: number of context tokens before the first block

        Returns:
            noise_input_ids: [bsz, seq_len]
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        noise_input_ids = input_ids.clone()
        block_part = noise_input_ids[:, context_len:]
        block_seq_len = block_part.shape[1]

        positions = torch.arange(block_seq_len, device=device)
        is_block_start = (positions % self.block_size) == 0
        mask = ~is_block_start.unsqueeze(0).expand(bsz, -1)
        block_part[mask] = self.mask_token_id
        noise_input_ids[:, context_len:] = block_part

        return noise_input_ids

    # ------------------------------------------------------------------
    # Attention mask builders
    # ------------------------------------------------------------------

    def _get_or_create_block_mask(
        self,
        bsz: int,
        seq_len: int,
        context_len: int,
        device: torch.device,
    ) -> "BlockMask":
        """Get cached BlockMask or create a new one for LoRA full-sequence attention.

        Mask rules (same as build_dflash_full_attn_mask_fast, but zero extra memory):
          - context token i → attends to j <= i  (standard causal)
          - block token i (in block b) → attends to all context + same block (bidirectional)

        Q_LEN == KV_LEN == seq_len (no context/noise KV concat like non-LoRA version).
        """
        if (
            self._cached_block_mask is not None
            and self._cached_seq_len == seq_len
            and self._cached_context_len == context_len
            and self._cached_bsz == bsz
        ):
            return self._cached_block_mask

        block_size = self.block_size
        _context_len = context_len

        def dflash_lora_mask_fn(b, h, q_idx, kv_idx):
            # Context query: standard causal
            is_q_ctx = q_idx < _context_len
            ctx_visible = is_q_ctx & (kv_idx <= q_idx)

            # Block query: attend to all context + same block (bidirectional)
            is_q_block = q_idx >= _context_len
            is_k_ctx = kv_idx < _context_len
            q_block_id = (q_idx - _context_len) // block_size
            k_block_id = (kv_idx - _context_len) // block_size

            block_attend_ctx = is_q_block & is_k_ctx
            block_attend_same = is_q_block & (~is_k_ctx) & (q_block_id == k_block_id)
            block_visible = block_attend_ctx | block_attend_same

            return ctx_visible | block_visible

        block_mask = create_block_mask(
            dflash_lora_mask_fn,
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
        """
        Vectorized 4D additive attention mask [bsz, 1, seq_len, seq_len].

        Rules:
          - context token i → attends to j <= i (standard causal)
          - block token i (in block b) → attends to:
              * all context tokens (j < context_len)
              * all tokens in block b (bidirectional within block)

        Returns additive mask: 0.0 = visible, -inf = masked.
        """
        NEG_INF = torch.finfo(dtype).min
        positions = torch.arange(seq_len, device=device)

        # Which block does each position belong to? context tokens get block_id = -1
        block_ids = torch.full((seq_len,), -1, dtype=torch.long, device=device)
        block_seq = positions[context_len:]
        block_ids[context_len:] = block_seq // self.block_size  # relative block index

        q_ids = block_ids.unsqueeze(1)  # [seq_len, 1]
        k_ids = block_ids.unsqueeze(0)  # [1, seq_len]
        q_pos = positions.unsqueeze(1)  # [seq_len, 1]
        k_pos = positions.unsqueeze(0)  # [1, seq_len]

        is_q_context = q_ids < 0   # [seq_len, 1]
        is_k_context = k_ids < 0   # [1, seq_len]

        # context query: causal
        ctx_q_visible = is_q_context & (k_pos <= q_pos)

        # block query: attend to context + same block
        block_q_attend_ctx = (~is_q_context) & is_k_context
        block_q_attend_same = (~is_q_context) & (~is_k_context) & (q_ids == k_ids)
        block_q_visible = block_q_attend_ctx | block_q_attend_same

        visible = ctx_q_visible | block_q_visible  # [seq_len, seq_len]

        mask = torch.full((seq_len, seq_len), NEG_INF, device=device, dtype=dtype)
        mask[visible] = 0.0

        return mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)

    def _compute_loss_weights(
        self,
        seq_len: int,
        context_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Loss weight per position: 0 for context and block anchors, 1 (or decay) for block non-anchors.
        """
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

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def _full_lm_loss(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        combined_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Original non-chunked logits + loss computation."""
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

    def _chunked_lm_loss(
        self,
        hidden: torch.Tensor,
        lm_head: nn.Module,
        input_ids: torch.Tensor,
        combined_mask: torch.Tensor,
        effective_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chunked lm_head + loss: avoids materializing full [bsz, seq, vocab] logits.

        Processes the sequence in chunks of lm_head_chunk_size. Each chunk uses
        gradient checkpointing so logits are recomputed (not stored) during backward.
        Peak logits memory: O(chunk_size * vocab_size) instead of O(seq_len * vocab_size).
        """
        chunk_size = self.lm_head_chunk_size

        # 1. Accuracy: compute argmax per chunk (no_grad, no memory concern)
        with torch.no_grad():
            preds_chunks = []
            for start in range(0, effective_len, chunk_size):
                end = min(start + chunk_size, effective_len)
                chunk_logits = lm_head(hidden[:, start:end, :])
                preds_chunks.append(chunk_logits.argmax(dim=-1))
            preds = torch.cat(preds_chunks, dim=1)

        # 2. Loss: chunked with gradient checkpointing
        total_loss = torch.tensor(0.0, device=hidden.device)
        total_weight = torch.tensor(0.0, device=hidden.device)

        def _chunk_ce(h_chunk, labels_chunk, weights_chunk):
            logits_chunk = lm_head(h_chunk)
            logits_flat = logits_chunk.reshape(-1, logits_chunk.size(-1))
            labels_flat = labels_chunk.reshape(-1)
            weights_flat = weights_chunk.reshape(-1)
            active = weights_flat > 1e-6
            if not active.any():
                return logits_flat.sum() * 0, weights_flat.sum() * 0
            per_token = F.cross_entropy(
                logits_flat[active], labels_flat[active], reduction="none"
            )
            return (per_token * weights_flat[active]).sum(), weights_flat[active].sum()

        for start in range(0, effective_len, chunk_size):
            end = min(start + chunk_size, effective_len)
            chunk_loss, chunk_weight = grad_checkpoint(
                _chunk_ce,
                hidden[:, start:end, :],
                input_ids[:, start:end],
                combined_mask[:, start:end],
                use_reentrant=False,
            )
            total_loss = total_loss + chunk_loss
            total_weight = total_weight + chunk_weight

        loss = total_loss / total_weight.clamp_min(1e-8)
        return loss, preds

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        context_len: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for DFlash LoRA training.

        Args:
            input_ids: [bsz, seq_len] — original token ids
            attention_mask: [bsz, seq_len] — padding mask (1=real, 0=pad)
            loss_mask: [bsz, seq_len] — which positions to compute loss on (assistant tokens)
            context_len: number of context tokens before blocks (0 = treat whole seq as blocks)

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

        # Prepare noisy input
        noise_input_ids = self.prepare_noise_input(input_ids, context_len)

        # Build DFlash attention mask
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

        # Position ids
        position_ids = torch.arange(effective_len, device=device).unsqueeze(0).expand(bsz, -1)

        # Loss weights: 0 for context + block anchors, 1 (or decay) for block non-anchors
        dflash_weights = self._compute_loss_weights(effective_len, context_len, device)
        combined_mask = loss_mask * dflash_weights.unsqueeze(0)

        # Forward + loss
        use_chunked = self.lm_head_chunk_size > 0 and effective_len > self.lm_head_chunk_size

        if use_chunked:
            # Get hidden states, then apply lm_head in chunks
            hidden = self.draft_model(
                input_ids=noise_input_ids,
                attention_mask=dflash_mask,
                position_ids=position_ids,
                output_hidden_states=True,
            )
            lm_head = self.draft_model.get_lm_head()
            loss, preds = self._chunked_lm_loss(
                hidden, lm_head, input_ids, combined_mask, effective_len,
            )
        else:
            # Standard path: get logits directly
            logits = self.draft_model(
                input_ids=noise_input_ids,
                attention_mask=dflash_mask,
                position_ids=position_ids,
            )
            loss, preds = self._full_lm_loss(logits, input_ids, combined_mask)

        # Accuracy (no grad)
        with torch.no_grad():
            accuracy = self._compute_accuracy(preds, input_ids, loss_mask, context_len, effective_block_len)

        return loss, accuracy

    def _compute_accuracy(
        self,
        preds: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        context_len: int,
        effective_block_len: int,
    ) -> torch.Tensor:
        """Block-wise acceptance rate: fraction of non-anchor block positions predicted correctly."""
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

            # Only non-anchor positions (pos 1..bs-1)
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
