"""DFlash LoRA Draft Model with Direct Layer Injection.

This module implements a draft model that:
1. Has the same architecture as the target model but with LoRA adapters
2. Receives target model's hidden states at each layer (layer-by-layer injection)
3. Does NOT maintain its own KV cache during generation
4. Generates multiple tokens in parallel based on injected context
"""

from typing import Optional, List
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


class DFlashLoRAInjectDraftModel(nn.Module):
    """
    Draft model with direct layer injection from target model.

    Key differences from standard DFlash:
    - No feature extraction layers (direct injection)
    - No separate KV cache maintenance
    - Layer-by-layer hidden state injection from target model
    """

    def __init__(
        self,
        base_model: nn.Module,
        block_size: int,
        mask_token_id: int,
    ):
        super().__init__()
        self.model = base_model
        self.block_size = block_size
        self.mask_token_id = mask_token_id

        # Get number of layers for injection
        if hasattr(self.model, 'get_base_model'):
            base = self.model.get_base_model()
        else:
            base = self.model

        if hasattr(base, 'model') and hasattr(base.model, 'layers'):
            self.num_layers = len(base.model.layers)
        else:
            raise ValueError("Cannot determine number of layers in base model")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list] = None,
        block_size: int = 16,
        mask_token_id: int = 151669,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "cuda",
        trust_remote_code: bool = False,
        attn_implementation: str = "sdpa",
        **kwargs,
    ) -> "DFlashLoRAInjectDraftModel":
        """
        Load a draft model with LoRA adapters.

        Args:
            attn_implementation: 'sdpa', 'eager', or 'flex_attention'
                Do NOT use 'flash_attention_2' - it doesn't support custom masks
        """
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            output_hidden_states=True,  # Required for layer injection
            **kwargs,
        )
        base_model = base_model.cuda()

        # Add LoRA adapters
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
        )
        base_model = get_peft_model(base_model, lora_config)

        # Ensure LoRA params match base dtype
        for param in base_model.parameters():
            if param.requires_grad and param.dtype != torch_dtype:
                param.data = param.data.to(torch_dtype)

        base_model.print_trainable_parameters()

        return cls(
            base_model=base_model,
            block_size=block_size,
            mask_token_id=mask_token_id,
        )

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable(**kwargs)

    def parameters(self, *args, **kwargs):
        return self.model.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self.model.named_parameters(*args, **kwargs)

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def save_pretrained(self, save_dir: str, **kwargs):
        """Save only the LoRA adapter weights."""
        self.model.save_pretrained(save_dir, **kwargs)

    def get_lm_head(self) -> nn.Module:
        """Return reference to lm_head."""
        base_model = self.model.get_base_model()
        return base_model.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_hidden_states: Optional[List[torch.Tensor]] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        """
        Forward pass with optional layer-by-layer injection.

        Args:
            input_ids: [bsz, seq_len] - input tokens (context + mask tokens for block)
            attention_mask: DFlash attention mask (4D or BlockMask)
            target_hidden_states: Optional list of [bsz, ctx_len, hidden_dim] tensors,
                one per layer from target model. If provided, these are injected
                at each layer to provide accurate context.
            position_ids: [bsz, seq_len]
            use_cache: whether to use KV cache (False during training)
            output_hidden_states: if True, return hidden states instead of logits

        Returns:
            logits [bsz, seq_len, vocab_size] or hidden_states [bsz, seq_len, hidden_dim]
        """
        if target_hidden_states is not None:
            # Training mode with injection
            return self._forward_with_injection(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_hidden_states=target_hidden_states,
                position_ids=position_ids,
                output_hidden_states=output_hidden_states,
            )
        else:
            # Standard forward (e.g., for inference without injection)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                output_hidden_states=output_hidden_states,
            )
            if output_hidden_states:
                return outputs.hidden_states[-1]
            return outputs.logits

    def _forward_with_injection(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_hidden_states: List[torch.Tensor],
        position_ids: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ):
        """
        Forward pass with layer-by-layer injection of target hidden states.

        The key idea: at each layer, we concatenate the target's hidden state
        (accurate context) with the draft's hidden state (noisy block tokens),
        so the draft model attends to precise context while generating the block.
        """
        # Get base model
        if hasattr(self.model, 'get_base_model'):
            base_model = self.model.get_base_model()
        else:
            base_model = self.model

        # Get model components
        if hasattr(base_model, 'model'):
            # Qwen3/Llama style: model.embed_tokens, model.layers, model.norm
            embed_tokens = base_model.model.embed_tokens
            layers = base_model.model.layers
            norm = base_model.model.norm
            lm_head = base_model.lm_head
        else:
            raise ValueError("Unsupported model structure")

        # Embed input tokens
        hidden_states = embed_tokens(input_ids)
        bsz, seq_len, hidden_dim = hidden_states.shape

        # Determine context length from target hidden states
        ctx_len = target_hidden_states[0].shape[1] if target_hidden_states else 0

        # Process through each layer with injection
        for layer_idx, layer in enumerate(layers):
            if target_hidden_states and layer_idx < len(target_hidden_states):
                # Inject target hidden state as context
                target_ctx = target_hidden_states[layer_idx]  # [bsz, ctx_len, hidden_dim]

                # Concatenate: [target_context | draft_tokens]
                # Draft model only processes the block tokens, but attends to target context
                layer_input = torch.cat([target_ctx, hidden_states], dim=1)

                # Compute position embeddings for the concatenated sequence
                if hasattr(base_model.model, 'rotary_emb'):
                    rotary_emb = base_model.model.rotary_emb
                    if position_ids is not None:
                        # Extend position_ids to cover target context
                        target_pos = torch.arange(ctx_len, device=position_ids.device).unsqueeze(0).expand(bsz, -1)
                        extended_pos = torch.cat([target_pos, position_ids], dim=1)
                        position_embeddings = rotary_emb(layer_input, extended_pos)
                    else:
                        # Create position_ids for the full concatenated sequence
                        full_seq_len = ctx_len + seq_len
                        extended_pos = torch.arange(full_seq_len, device=layer_input.device).unsqueeze(0).expand(bsz, -1)
                        position_embeddings = rotary_emb(layer_input, extended_pos)
                else:
                    position_embeddings = None

                # Adjust attention mask to cover concatenated sequence
                # Original mask: [bsz, 1, seq_len, seq_len] for draft tokens only
                # Need: [bsz, 1, ctx_len + seq_len, ctx_len + seq_len] for full sequence
                if attention_mask is not None and attention_mask.dim() == 4:
                    bsz_mask, _, q_len, kv_len = attention_mask.shape
                    full_seq_len = ctx_len + seq_len

                    # Create full attention mask for concatenated sequence
                    # Target context part: causal mask (each position attends to previous positions)
                    ctx_mask_full = torch.zeros(
                        bsz_mask, 1, ctx_len, full_seq_len,
                        dtype=attention_mask.dtype,
                        device=attention_mask.device
                    )
                    # Context tokens use causal attention within context
                    for i in range(ctx_len):
                        ctx_mask_full[:, :, i, :i+1] = 0  # Can attend to positions 0..i

                    # Draft tokens part: attend to all context + use original mask for draft part
                    draft_mask_full = torch.full(
                        (bsz_mask, 1, seq_len, full_seq_len),
                        torch.finfo(attention_mask.dtype).min,
                        dtype=attention_mask.dtype,
                        device=attention_mask.device
                    )
                    # Draft tokens can attend to all context
                    draft_mask_full[:, :, :, :ctx_len] = 0
                    # Draft tokens use original mask for draft part
                    draft_mask_full[:, :, :, ctx_len:] = attention_mask

                    # Concatenate context and draft masks
                    extended_mask = torch.cat([ctx_mask_full, draft_mask_full], dim=2)
                else:
                    extended_mask = attention_mask

                # Adjust position_ids if needed
                if position_ids is not None:
                    # Target context uses its original positions, draft uses continuation
                    target_pos = torch.arange(
                        ctx_len, device=position_ids.device
                    ).unsqueeze(0).expand(bsz, -1)
                    extended_pos = torch.cat([target_pos, position_ids], dim=1)
                else:
                    extended_pos = None

                # Forward through layer
                layer_output = layer(
                    layer_input,
                    attention_mask=extended_mask,
                    position_ids=extended_pos,
                    position_embeddings=position_embeddings,
                )

                # Extract only the draft portion (discard target context output)
                if isinstance(layer_output, tuple):
                    hidden_states = layer_output[0][:, ctx_len:, :]
                else:
                    hidden_states = layer_output[:, ctx_len:, :]
            else:
                # No injection for this layer (standard forward)
                layer_output = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                if isinstance(layer_output, tuple):
                    hidden_states = layer_output[0]
                else:
                    hidden_states = layer_output

        # Final norm
        hidden_states = norm(hidden_states)

        if output_hidden_states:
            return hidden_states

        # Project to vocabulary
        logits = lm_head(hidden_states)
        return logits
