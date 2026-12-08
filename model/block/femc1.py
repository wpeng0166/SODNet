import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class DualCrossAttention(nn.Module):

    def __init__(self, dim, dim_head=32, heads=8):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k1 = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v1 = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k2 = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v2 = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale1 = nn.Parameter(torch.ones(heads, 1, 1))
        self.rescale2 = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj1 = nn.Linear(dim_head * heads, dim, bias=True)
        self.proj2 = nn.Linear(dim_head * heads, dim, bias=True)

    def forward(self, x1, x2, x3):
        """
        x1: [b, c, h, w] -> 待增强特征1 (例如 T1 特征)
        x2: [b, c, h, w] -> 待增强特征2 (例如 T2 特征)
        x3: [b, c, h, w] -> 引导特征 (例如 T1和T2的融合特征或差异特征)
        返回: x1_enh, x2_enh，形状均为 [b, c, h, w]
        """
        x1 = x1.permute(0, 2, 3, 1)
        x2 = x2.permute(0, 2, 3, 1)
        x3 = x3.permute(0, 2, 3, 1)
        res1, res2 = (x1, x2)
        b, h, w, c = x1.shape
        x1_flat = x1.reshape(b, h * w, c)
        x2_flat = x2.reshape(b, h * w, c)
        x3_flat = x3.reshape(b, h * w, c)
        q_inp = self.to_q(x3_flat)
        k1_inp = self.to_k1(x1_flat)
        v1_inp = self.to_v1(x1_flat)
        k2_inp = self.to_k2(x2_flat)
        v2_inp = self.to_v2(x2_flat)
        q = rearrange(q_inp, 'b n (h d) -> b h d n', h=self.num_heads)
        k1 = rearrange(k1_inp, 'b n (h d) -> b h d n', h=self.num_heads)
        v1 = rearrange(v1_inp, 'b n (h d) -> b h d n', h=self.num_heads)
        k2 = rearrange(k2_inp, 'b n (h d) -> b h d n', h=self.num_heads)
        v2 = rearrange(v2_inp, 'b n (h d) -> b h d n', h=self.num_heads)
        q = F.normalize(q, dim=-2, p=2)
        k1 = F.normalize(k1, dim=-2, p=2)
        k2 = F.normalize(k2, dim=-2, p=2)
        attn1 = k1 @ q.transpose(-2, -1) * self.rescale1
        attn1 = attn1.softmax(dim=-1)
        attn2 = k2 @ q.transpose(-2, -1) * self.rescale2
        attn2 = attn2.softmax(dim=-1)
        out1 = attn1 @ v1
        out2 = attn2 @ v2
        out1 = out1.permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
        out2 = out2.permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
        out1 = self.proj1(out1).view(b, h, w, c)
        out2 = self.proj2(out2).view(b, h, w, c)
        x1_enh = out1 + res1
        x2_enh = out2 + res2
        x1_enh = x1_enh.permute(0, 3, 1, 2)
        x2_enh = x2_enh.permute(0, 3, 1, 2)
        return (x1_enh, x2_enh)
