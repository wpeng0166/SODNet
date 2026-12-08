import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class Dilated_SMSA(nn.Module):

    def __init__(self, dim: int, gate_layer: str='sigmoid'):
        super(Dilated_SMSA, self).__init__()
        self.dim = dim
        assert dim % 4 == 0, 'The dimension of input feature should be divisible by 4.'
        self.group_chans = group_chans = dim // 4
        self.conv_d1 = nn.Conv1d(group_chans, group_chans, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv_d2 = nn.Conv1d(group_chans, group_chans, kernel_size=3, padding=2, dilation=2, bias=False)
        self.conv_d3 = nn.Conv1d(group_chans, group_chans, kernel_size=3, padding=3, dilation=3, bias=False)
        self.conv_d4 = nn.Conv1d(group_chans, group_chans, kernel_size=3, padding=4, dilation=4, bias=False)
        self.channel_mixer_h = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.channel_mixer_w = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.sa_gate = nn.Softmax(dim=2) if gate_layer == 'softmax' else nn.Sigmoid()
        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)

    def forward(self, x: torch.Tensor):
        b, c, h_, w_ = x.size()
        x_h = x.mean(dim=3)
        l1, l2, l3, l4 = torch.split(x_h, self.group_chans, dim=1)
        feat_h = torch.cat((self.conv_d1(l1), self.conv_d2(l2), self.conv_d3(l3), self.conv_d4(l4)), dim=1)
        x_h_attn = self.channel_mixer_h(feat_h)
        x_h_attn = self.sa_gate(self.norm_h(x_h_attn))
        x_h_attn = x_h_attn.view(b, c, h_, 1)
        x_w = x.mean(dim=2)
        r1, r2, r3, r4 = torch.split(x_w, self.group_chans, dim=1)
        feat_w = torch.cat((self.conv_d1(r1), self.conv_d2(r2), self.conv_d3(r3), self.conv_d4(r4)), dim=1)
        x_w_attn = self.channel_mixer_w(feat_w)
        x_w_attn = self.sa_gate(self.norm_w(x_w_attn))
        x_w_attn = x_w_attn.view(b, c, 1, w_)
        return (x_h_attn, x_w_attn)

class OrthogonalFormer(nn.Module):
    """
    🌟 终极创新模块: OrthogonalFormer (正交 Transformer)
    包含: 
    1. Pre-Norm 特征防爆机制
    2. 正交跨轴互补注入 (Orthogonal Cross-Axial Injection)
    3. DWConv 抗十字网格伪影投影 (Anti-Artifact Mix-FFN)
    4. 纯净 Identity 残差底座
    """

    def __init__(self, dim, heads=8, bias=False):
        super().__init__()
        self.num_heads = heads
        self.dim = dim
        total_attn_dim = dim
        self.dim_head = dim // heads
        self.norm = nn.GroupNorm(1, dim)
        self.qkv = nn.Conv2d(dim, total_attn_dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(total_attn_dim * 3, total_attn_dim * 3, kernel_size=3, stride=1, padding=1, groups=total_attn_dim * 3, bias=bias)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Sequential(nn.Conv2d(total_attn_dim, dim, kernel_size=1, bias=False), nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False), nn.SiLU(inplace=True), nn.Conv2d(dim, dim, kernel_size=1, bias=bias))
        self.spatial_gating = Dilated_SMSA(dim=dim)

    def dual_attention_fullres(self, q, k, v, x, x_h_attn, x_w_attn):
        B, C, H, W = q.shape
        q_h = rearrange(q, 'b (g d) h w -> (b h) g w d', g=self.num_heads)
        k_h = rearrange(k, 'b (g d) h w -> (b h) g w d', g=self.num_heads)
        v_h = rearrange(v, 'b (g d) h w -> (b h) g w d', g=self.num_heads)
        q_h = F.normalize(q_h, dim=-1)
        k_h = F.normalize(k_h, dim=-1)
        attn_h = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.rescale
        out_h = torch.matmul(attn_h.softmax(dim=-1), v_h)
        out_h = rearrange(out_h, '(b h) g w d -> b (g d) h w', b=B, h=H)
        out_h = out_h + x * x_w_attn
        q_v = rearrange(q, 'b (g d) h w -> (b w) g h d', g=self.num_heads)
        k_v = rearrange(k, 'b (g d) h w -> (b w) g h d', g=self.num_heads)
        v_v = rearrange(v, 'b (g d) h w -> (b w) g h d', g=self.num_heads)
        q_v = F.normalize(q_v, dim=-1)
        k_v = F.normalize(k_v, dim=-1)
        attn_v = torch.matmul(q_v, k_v.transpose(-2, -1)) * self.rescale
        out_v = torch.matmul(attn_v.softmax(dim=-1), v_v)
        out_v = rearrange(out_v, '(b w) g h d -> b (g d) h w', b=B, w=W)
        out_v = out_v + x * x_h_attn
        out_final = self.proj((out_h + out_v) * 0.5)
        return out_final

    def forward(self, x):
        """ 输入输出无损维持 [B, C, H, W] """
        x_h_attn, x_w_attn = self.spatial_gating(x)
        x_norm = self.norm(x)
        qkv = self.qkv_dwconv(self.qkv(x_norm))
        q, k, v = qkv.chunk(3, dim=1)
        out_chw = self.dual_attention_fullres(q, k, v, x, x_h_attn, x_w_attn)
        out = out_chw + x
        return out
