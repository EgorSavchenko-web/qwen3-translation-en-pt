from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class QwenDenseConfig:
    vocab_size: int
    hidden_size: int = 256
    intermediate_size: int = 768
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 32
    max_position_embeddings: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True

    def __post_init__(self):
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.num_key_value_heads < self.num_attention_heads
        assert self.head_dim % 2 == 0
        assert self.vocab_size > 0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"RMSNorm width must be positive, got {dim}")
        self.dim = dim
        self.eps = eps
        # Learned scale (gamma), initialized to ones; no bias, no mean subtraction.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Input/output: [..., dim].
        if x.size(-1) != self.dim:
            raise ValueError(f"RMSNorm expected last dim {self.dim}, got {x.size(-1)}")
        input_dtype = x.dtype
        x32 = x.float()
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Normalize in float32, then return in the input dtype.
        return (x32 * inv_rms).to(input_dtype) * self.weight.to(input_dtype)


def rotate_half(x):
    # [a, b] -> [-b, a], where a and b are the two halves of the last dim.
    half = x.size(-1) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=1_000_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        # theta_i = theta^(-2i / d_h), i = 0 .. d_h/2 - 1. Derived from the config,
        # so it is not stored in the checkpoint (persistent=False).
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.register_buffer("inv_freq", theta ** (-exponents), persistent=False)

    def forward(self, q, k, position_ids):
        # q: [B, Hq, T, dh], k: [B, Hkv, T, dh]
        # position_ids: [B, T]; return rotated (q, k).
        if q.size(-1) != self.head_dim or k.size(-1) != self.head_dim:
            raise ValueError("Q/K head width does not match RoPE head_dim")
        if position_ids.shape != (q.size(0), q.size(2)):
            raise ValueError(f"position_ids must be [B, T], got {tuple(position_ids.shape)}")

        # Angles p * theta_i in float32 on the input device: [B, T, dh/2].
        inv_freq = self.inv_freq.to(device=q.device, dtype=torch.float32)
        angles = position_ids.to(device=q.device, dtype=torch.float32)[..., None] * inv_freq
        # Duplicate to full width (split-half layout) and add a head axis: [B, 1, T, dh].
        angles = torch.cat((angles, angles), dim=-1)[:, None]
        cos, sin = angles.cos(), angles.sin()

        q_rot = q * cos.to(q.dtype) + rotate_half(q) * sin.to(q.dtype)
        k_rot = k * cos.to(k.dtype) + rotate_half(k) * sin.to(k.dtype)
        return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads  # query heads per KV head
        self.scale = self.head_dim ** -0.5

        d_model, d_head = config.hidden_size, config.head_dim
        # Separate bias-free projections; H_q * d_h may differ from D.
        self.q_proj = nn.Linear(d_model, self.num_heads * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * d_head, bias=False)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * d_head, bias=False)
        self.o_proj = nn.Linear(self.num_heads * d_head, d_model, bias=False)
        # QK-Norm: one learned scale of width d_h per projection, shared by all heads.
        self.q_norm = RMSNorm(d_head, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(d_head, eps=config.rms_norm_eps)
        self.rotary = RotaryEmbedding(d_head, theta=config.rope_theta)

    def forward(self, hidden_states, attention_mask, position_ids):
        # hidden_states: [B, T, D], output: [B, T, D].
        # Explicitly construct scores, masks, softmax, and weighted values.
        B, T, _ = hidden_states.shape
        d_head = self.head_dim

        # Project, split heads ([B, T, H, dh]), normalize Q/K per head, move heads to dim 1.
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, self.num_heads, d_head))
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, self.num_kv_heads, d_head))
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, d_head)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # RoPE after QK-Norm, on Q and K only.
        q, k = self.rotary(q, k, position_ids)

        # KV head j serves the consecutive query heads j*g, ..., j*g + g - 1.
        k = k.repeat_interleave(self.num_groups, dim=1)  # [B, Hq, T, dh]
        v = v.repeat_interleave(self.num_groups, dim=1)  # [B, Hq, T, dh]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, Hq, T, T]

        # Key s is visible to query t iff s <= t and key s is a real token.
        causal = torch.ones(T, T, dtype=torch.bool, device=scores.device).tril()
        key_is_real = attention_mask.to(device=scores.device, dtype=torch.bool)[:, None, None, :]
        allowed = causal[None, None] & key_is_real  # [B, 1, T, T]

        scores = scores.float().masked_fill(~allowed, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)  # softmax in float32

        out = torch.matmul(probs, v)  # [B, Hq, T, dh]
        out = out.transpose(1, 2).reshape(B, T, self.num_heads * d_head)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d_model, d_ff = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        # [B, T, D] -> [B, T, I] -> [B, T, D]; the same MLP for every token.
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenDenseDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Two independent pre-norms: one before attention, one before the MLP.
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, attention_mask, position_ids):
        u = x + self.attn(self.attn_norm(x), attention_mask, position_ids)
        return u + self.mlp(self.mlp_norm(u))


class QwenDenseForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # A new module per layer, so layers never share parameters.
        self.layers = nn.ModuleList(
            QwenDenseDecoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            # Tie after init: the head reuses the embedding matrix [V, D].
            self.lm_head.weight = self.embed_tokens.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, input_ids, attention_mask=None):
        # input_ids: [B, T]. Default mask: all ones.
        if input_ids.dim() != 2 or input_ids.size(1) == 0:
            raise ValueError(f"input_ids must be a non-empty [B, T] tensor, got {tuple(input_ids.shape)}")
        B, T = input_ids.shape
        if T > self.config.max_position_embeddings:
            raise ValueError(f"Sequence length {T} exceeds the context window "
                             f"{self.config.max_position_embeddings}")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        if not bool(attention_mask[:, 0].all()):
            # Right padding only: a real first token keeps every attention row non-empty.
            raise ValueError("Every sequence must start with a real token (right padding only)")

        # Absolute positions 0..T-1 for every (right-padded) row; used only by RoPE.
        position_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)

        hidden = self.embed_tokens(input_ids)  # no sqrt(D) scaling, no absolute embeddings
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, position_ids)
        # Raw next-token logits [B, T, V]; the label shift is done outside the model.
        return self.lm_head(self.norm(hidden))

