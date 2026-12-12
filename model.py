import torch
from torch import nn
from torch.nn import functional as F


def rotate(x: torch.Tensor, offset=0):
    seq_len = x.shape[-2]
    d_head = x.shape[-1]
    pair = torch.arange(d_head//2, device=x.device)
    w = 10000 ** (-2*pair/d_head)
    idx = torch.arange(seq_len, device=x.device).unsqueeze(-1)
    even = x[:, :, :, 0::2]
    odd = x[:, :, :, 1::2]
    cos = torch.cos(w*(idx+offset)).to(x.dtype)
    sin = torch.sin(w*(idx+offset)).to(x.dtype)
    new_even = even*cos - odd*sin
    new_odd = even*sin + odd*cos
    result = torch.stack([new_even, new_odd], dim=-1).reshape(x.shape)
    return result


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, context_len, num_heads):
        assert d_model % num_heads == 0
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones((context_len, context_len), dtype=torch.bool)))

    def forward(self, x: torch.Tensor, past_kv=None, use_cache=False):
        batch_size, seq_length, d_model = x.shape
        K = self.Wk(x).reshape(batch_size, seq_length, self.num_heads, -1).transpose(1, 2)
        Q = self.Wq(x).reshape(batch_size, seq_length, self.num_heads, -1).transpose(1, 2)
        V = self.Wv(x).reshape(batch_size, seq_length, self.num_heads, -1).transpose(1, 2)
        if past_kv is None:
            # x: [B, T, D]
            K = rotate(K)
            Q = rotate(Q)
        else:
            # x: [B, T, D]
            # W*: [D, D]
            # K: [B, H, T, Dh]
            K = torch.cat([past_kv[0], rotate(K, past_kv[0].shape[2])], dim=2)
            V = torch.cat([past_kv[1], V], dim=2)
            Q = rotate(Q, past_kv[0].shape[2])
        output = F.scaled_dot_product_attention(Q, K, V, is_causal=past_kv is None)
        output = self.proj(output.transpose(1, 2).reshape(batch_size, seq_length, -1))
        if use_cache:
            return output, (K, V)
        else:
            return output

class MLP(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.up_proj = nn.Linear(d_model, 8 * d_model // 3, bias=False)
        self.gate_proj = nn.Linear(d_model, 8 * d_model // 3, bias=False)
        self.down_proj = nn.Linear(8 * d_model // 3, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))

class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, context_len: int, num_heads: int):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, context_len, num_heads)
        self.ln1 = nn.RMSNorm(d_model)
        self.ffn = MLP(d_model)
        self.ln2 = nn.RMSNorm(d_model)

    def forward(self, x: torch.Tensor, past_kv=None, use_cache=False):
        if use_cache:
            attn_out, present_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        else:
            attn_out = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x+attn_out
        x = x+self.ffn(self.ln2(x))
        if use_cache:
            return x, present_kv
        else:
            return x

class Transformer(nn.Module):
    def __init__(self, d_model: int, context_len: int, num_layers: int, num_heads: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.context_len = context_len
        self.emb = nn.Embedding(vocab_size, d_model)
        self.attn = nn.Sequential(*[AttentionBlock(d_model, context_len, num_heads) for i in range(num_layers)])
        self.ln = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward(self, x: torch.Tensor, past_kvs=None, use_cache=False):
        # past_kvs: [L, B, H, T, Dh]
        seq_len = x.shape[1]
        x = self.emb(x)
        present_kvs = []
        for i, layer in enumerate(self.attn):
            if use_cache:
                x, present_kv = layer(x, past_kv=past_kvs[i] if past_kvs is not None else None, use_cache=use_cache)
                present_kvs.append(present_kv)
            else:
                x = layer(x, past_kv=past_kvs[i] if past_kvs is not None else None, use_cache=use_cache)
        logits = self.lm_head(self.ln(x))
        if use_cache:
            return logits, present_kvs
        else:
            return logits

    def resize_token_embeddings(self, new_vocab_size: int):
        old_vocab_size = self.emb.num_embeddings
        if new_vocab_size == old_vocab_size:
            return

        device = self.emb.weight.device
        dtype = self.emb.weight.dtype

        new_emb = nn.Embedding(new_vocab_size, self.d_model, device=device, dtype=dtype)
        with torch.no_grad():
            n = min(old_vocab_size, new_vocab_size)
            new_emb.weight[:n].copy_(self.emb.weight[:n])
            if new_vocab_size > old_vocab_size:
                mean_vec = self.emb.weight.mean(dim=0, keepdim=True)
                new_emb.weight[old_vocab_size:].copy_(mean_vec)

        self.emb = new_emb
        self.lm_head = nn.Linear(self.d_model, new_vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.weight = self.emb.weight
