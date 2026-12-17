import math
import torch
import torch.nn as nn


class Linear(nn.Module):
    """不带 bias 的线性层，权重形状 (d_out, d_in)，前向返回 x @ W.T。"""

    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in, device=device, dtype=dtype))
        # 截断正态初始化：方差 2/(d_in+d_out)，截断在 [-3σ, 3σ]
        std = math.sqrt(2.0 / (d_in + d_out))
        with torch.no_grad():
            self.weight.normal_(mean=0.0, std=std)
            torch.clamp_(self.weight, -3 * std, 3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_in) -> (..., d_out)
        return x @ self.weight.T


class Embedding(nn.Module):
    """可学习查表，权重形状 (vocab_size, d_model)，初始化方差 1、截断 [-3, 3]。"""

    def __init__(self, vocab_size: int, d_model: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model, device=device, dtype=dtype))
        with torch.no_grad():
            self.weight.normal_(mean=0.0, std=1.0)
            torch.clamp_(self.weight, -3.0, 3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (...,) -> (..., d_model)
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """只做缩放不做中心化：x / sqrt(mean(x^2) + eps) * gamma。"""

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在最后一维上求均方
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """数值稳定的 softmax：先减每行最大值再 exp 归一化。"""
    x_max = x.max(dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

class SwiGLU(nn.Module):
    """SwiGLU 前馈网络：W2(SiLU(W1 x) ⊙ W3 x)，三个线性层都不带 bias。"""

    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        if d_ff is None:
            # (8/3) * d_model，向上取整到 64 的倍数
            d_ff = int(8.0 / 3.0 * d_model)
            d_ff = ((d_ff + 63) // 64) * 64
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(x) = x * sigmoid(x)，手写不用 F.silu
        gate = self.w1(x)
        silu = gate * torch.sigmoid(gate)
        return self.w2(silu * self.w3(x))
    
class RoPE(nn.Module):
    """旋转位置编码：对 Q/K 按位置旋转，不引入可学习参数。"""

    def __init__(self, d_k: int, max_seq_len: int = 8192, theta: float = 10000.0, device=None, dtype=None):
        super().__init__()
        assert d_k % 2 == 0, "d_k 必须是偶数"
        # 频率：theta^(-2i/d_k)，i = 0..d_k/2-1
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k))
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        # freqs: (max_seq_len, d_k/2)
        freqs = torch.outer(positions, inv_freq)
        # 存 cos/sin，形状 (max_seq_len, d_k/2)
        self.register_buffer("cos", torch.cos(freqs).to(dtype=dtype), persistent=False)
        self.register_buffer("sin", torch.sin(freqs).to(dtype=dtype), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        """
        x: (..., T, d_k)
        token_positions: (..., T) 可选，默认 0..T-1
        返回同形状的旋转后张量。
        """
        T = x.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(T, device=x.device)
        cos = self.cos[token_positions]  # (..., T, d_k/2)
        sin = self.sin[token_positions]

        # 把最后一维拆成偶数位和奇数位
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        # 旋转： (x_even*cos - x_odd*sin, x_even*sin + x_odd*cos)
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        # 交错拼回 (..., T, d_k)
        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out
    
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 8192,
                 theta: float = 10000.0, use_rope: bool = False, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.use_rope = use_rope
        if use_rope:
            self.rope = RoPE(self.head_dim, max_seq_len, theta, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: (..., T, d_model)
        *batch_dims, T, _ = x.shape
        q = self.q_proj(x)  # (..., T, d_model)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 拆多头: (..., T, H, Dh) -> (..., H, T, Dh)
        def split_heads(t):
            t = t.view(*batch_dims, T, self.num_heads, self.head_dim)
            return t.transpose(-3, -2)

        q = split_heads(q)  # (..., H, T, Dh)
        k = split_heads(k)
        v = split_heads(v)

        if self.use_rope:
            # RoPE 作用在最后一维 head_dim 上，token_positions 形状 (..., T)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        # 缩放点积注意力
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (..., H, T, T)
        # 因果掩码
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = softmax(scores, dim=-1)  # (..., H, T, T)
        out = attn @ v  # (..., H, T, Dh)

        # 拼回头: (..., H, T, Dh) -> (..., T, d_model)
        out = out.transpose(-3, -2).reshape(*batch_dims, T, self.d_model)
        return self.output_proj(out)
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, max_seq_len, theta, use_rope=True,
            device=device, dtype=dtype,
        )
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        # Pre-Norm：先归一化再进子层，输出残差相加
        h = x + self.attn(self.ln1(x), token_positions)
        return h + self.ffn(self.ln2(h))
    
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers,
                 num_heads, d_ff, rope_theta, device=None, dtype=None):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta,
                             device=device, dtype=dtype)
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, in_indices):
        x = self.token_embeddings(in_indices)
        for block in self.layers:
            x = block(x)
        return self.lm_head(self.ln_final(x))
    
def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q: (..., queries, d_k), K: (..., keys, d_k), V: (..., keys, d_v)"""
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (..., queries, keys)
    if mask is not None:
        # mask 是 Bool，True 表示保留；False 置为 -inf
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, dim=-1)
    return attn @ V

def silu(x):
    return x * torch.sigmoid(x)