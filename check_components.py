import torch
from model import *

def tiny_config(**overrides):
    # H_q * d_h = 48 != D = 32 exercises the explicit head_dim path.
    params = dict(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=12,
                  max_position_embeddings=16)
    params.update(overrides)
    return QwenDenseConfig(**params)


def test_rmsnorm():
    norm = RMSNorm(8, eps=1e-6)
    assert torch.equal(norm.weight, torch.ones(8))
    assert [name for name, _ in norm.named_parameters()] == ["weight"]  # no bias
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(3, 5, 8)
    expected = norm.weight * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x), expected)
    assert norm(x.to(torch.bfloat16)).dtype == torch.bfloat16


def test_rope():
    rope = RotaryEmbedding(head_dim=8, theta=10_000.0)
    assert "inv_freq" not in rope.state_dict()
    torch.testing.assert_close(rope.inv_freq, 10_000.0 ** (-torch.arange(0, 8, 2) / 8))

    q, k = torch.randn(2, 4, 6, 8), torch.randn(2, 2, 6, 8)
    q_rot, k_rot = rope(q, k, torch.arange(6).expand(2, 6))
    assert q_rot.shape == q.shape and k_rot.shape == k.shape
    torch.testing.assert_close(q_rot[:, :, 0], q[:, :, 0])  # position 0 is the identity
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1))  # rotations keep norms

    # Split-half pairing: dims 0 and d_h/2 rotate together by the angle p * theta_0.
    e0 = torch.zeros(1, 1, 1, 8)
    e0[..., 0] = 1.0
    rotated, _ = rope(e0, e0, torch.tensor([[3]]))
    expected = torch.zeros_like(e0)
    expected[..., 0], expected[..., 4] = math.cos(3.0), math.sin(3.0)
    torch.testing.assert_close(rotated, expected)

    # <RoPE(a, m), RoPE(b, n)> depends only on the offset m - n.
    a, b = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(m, n):
        qa, _ = rope(a, a, torch.tensor([[m]]))
        _, kb = rope(b, b, torch.tensor([[n]]))
        return (qa * kb).sum()

    torch.testing.assert_close(score(5, 2), score(13, 10), atol=1e-5, rtol=1e-5)


def reference_attention(attn, x, mask):
    # Naive per-head loop: query head h reads KV head h // group; keys s <= t with mask 1.
    B, T, _ = x.shape
    dh, group = attn.head_dim, attn.num_groups
    q = attn.q_norm(attn.q_proj(x).view(B, T, attn.num_heads, dh)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(B, T, attn.num_kv_heads, dh)).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.num_kv_heads, dh).transpose(1, 2)
    q, k = attn.rotary(q, k, torch.arange(T).expand(B, T))
    out = torch.zeros(B, T, attn.num_heads, dh)
    for b in range(B):
        for h in range(attn.num_heads):
            j = h // group
            for t in range(T):
                keys = [s for s in range(t + 1) if mask[b, s] == 1]
                weights = torch.softmax(torch.stack([q[b, h, t] @ k[b, j, s] for s in keys])
                                        / math.sqrt(dh), dim=0)
                out[b, t, h] = sum(w * v[b, j, s] for w, s in zip(weights, keys))
    return attn.o_proj(out.reshape(B, T, -1))


def test_attention():
    cfg = tiny_config()
    attn = GroupedQueryAttention(cfg)
    D, Hq, Hkv, dh = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    assert attn.q_proj.weight.shape == (Hq * dh, D)
    assert attn.k_proj.weight.shape == attn.v_proj.weight.shape == (Hkv * dh, D)
    assert attn.o_proj.weight.shape == (D, Hq * dh)
    assert all(p.bias is None for p in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
    assert attn.q_norm is not attn.k_norm and attn.q_norm.dim == attn.k_norm.dim == dh

    # Non-trivial QK-Norm scales, so a wrong norm order or sharing would be detected.
    with torch.no_grad():
        attn.q_norm.weight.uniform_(0.5, 1.5)
        attn.k_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 6, D)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 0]])  # includes an interior hole
    pos = torch.arange(6).expand(2, 6)
    torch.testing.assert_close(attn(x, mask, pos), reference_attention(attn, x, mask),
                               atol=1e-5, rtol=1e-4)


def test_swiglu():
    cfg = tiny_config()
    mlp = SwiGLU(cfg)
    assert all(p.bias is None for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    x = torch.randn(2, 3, cfg.hidden_size)
    gate, up = x @ mlp.gate_proj.weight.T, x @ mlp.up_proj.weight.T
    expected = (gate * torch.sigmoid(gate) * up) @ mlp.down_proj.weight.T
    torch.testing.assert_close(mlp(x), expected)


def test_decoder_layer():
    cfg = tiny_config()
    layer = QwenDenseDecoderLayer(cfg)
    assert layer.attn_norm is not layer.mlp_norm
    with torch.no_grad():
        layer.attn_norm.weight.uniform_(0.5, 1.5)
        layer.mlp_norm.weight.uniform_(0.5, 1.5)
    x, mask, pos = torch.randn(2, 5, cfg.hidden_size), torch.ones(2, 5), torch.arange(5).expand(2, 5)
    u = x + layer.attn(layer.attn_norm(x), mask, pos)  # pre-norm residual sublayers
    torch.testing.assert_close(layer(x, mask, pos), u + layer.mlp(layer.mlp_norm(u)))


def test_causal_lm():
    cfg = tiny_config()
    model = QwenDenseForCausalLM(cfg).eval()
    V, D, I, L = cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    Hq, Hkv, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    # Structure: tied head, no biases, no dropout, independent layer parameters.
    assert model.lm_head.weight is model.embed_tokens.weight
    assert all(m.bias is None for m in model.modules() if isinstance(m, nn.Linear))
    assert not any(isinstance(m, nn.Dropout) for m in model.modules())
    layer_ptrs = [p.data_ptr() for layer in model.layers for p in layer.parameters()]
    assert len(layer_ptrs) == len(set(layer_ptrs))
    per_layer = D * Hq * dh + 2 * D * Hkv * dh + Hq * dh * D + 2 * dh + 3 * D * I + 2 * D
    assert sum(p.numel() for p in model.parameters()) == V * D + L * per_layer + D

    # Initialization: N(0, 0.02) weights, unit norm scales.
    assert abs(model.embed_tokens.weight.std().item() - 0.02) < 0.003
    assert all(torch.equal(m.weight, torch.ones_like(m.weight))
               for m in model.modules() if isinstance(m, RMSNorm))

    # RoPE is shift-invariant, so check the absolute positions 0..T-1 directly.
    seen_positions = []
    hook = model.layers[0].attn.rotary.register_forward_hook(
        lambda module, args, output: seen_positions.append(args[2]))
    ids = torch.randint(0, V, (2, 10))
    logits = model(ids)
    hook.remove()
    assert torch.equal(seen_positions[0], torch.arange(10).expand(2, 10))
    assert logits.shape == (2, 10, V)

    # Causality: changing future tokens leaves earlier logits unchanged.
    future = ids.clone()
    future[:, 6:] = torch.randint(0, V, (2, 4))
    torch.testing.assert_close(model(future)[:, :6], logits[:, :6])

    # Padding: row 1 has 7 real tokens. Real positions match the unpadded sequence,
    # and padded queries ignore padded keys (changing pad token 7 leaves position 8 unchanged).
    mask = torch.ones_like(ids)
    mask[1, 7:] = 0
    padded = model(ids, attention_mask=mask)
    torch.testing.assert_close(padded[1, :7], model(ids[1:, :7])[0], atol=1e-5, rtol=1e-4)
    other_pad = ids.clone()
    other_pad[1, 7] = (ids[1, 7] + 1) % V
    torch.testing.assert_close(model(other_pad, attention_mask=mask)[1, 8:], padded[1, 8:])

    # Context window and right-padding validation.
    for bad_ids, bad_mask in [(torch.zeros(1, cfg.max_position_embeddings + 1, dtype=torch.long), None),
                              (ids, torch.zeros_like(ids))]:
        try:
            model(bad_ids, attention_mask=bad_mask)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was not rejected")

    # One training step produces finite gradients for every parameter.
    model.train()
    F.cross_entropy(model(ids).reshape(-1, V), ids.reshape(-1)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


# Fork the CPU RNG so the tests do not change the seeded state used by the experiment.
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(0)
    for test in (test_rmsnorm, test_rope, test_attention, test_swiglu, test_decoder_layer,
                 test_causal_lm):
        test()
        print(f"{test.__name__}: passed")

