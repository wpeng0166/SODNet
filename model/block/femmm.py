import torch
import torch.nn as nn
import torch.nn.functional as F

class UltimateFeatureEnhancement(nn.Module):

    def __init__(self, in_channels_1: int, in_channels_2: int, out_channels: int=128):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels_1, out_channels, kernel_size=3, padding=1, bias=False)
        self.proj_2 = nn.Conv2d(in_channels_2, out_channels, kernel_size=3, padding=1, bias=False)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_1 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.fc_2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.joint_reduction = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False)
        mid_c = out_channels // 2
        self.branch3x3 = nn.Conv2d(mid_c, mid_c, kernel_size=3, padding=1, groups=mid_c, bias=False)
        self.branch5x5 = nn.Conv2d(mid_c, mid_c, kernel_size=5, padding=2, groups=mid_c, bias=False)
        self.mask_fusion = nn.Sequential(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False), nn.Sigmoid())
        self.final_conv = nn.Sequential(nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.GELU())

    def _channel_cross_attention(self, desc_1, desc_2):
        B, C, _, _ = desc_1.shape
        vec_1 = desc_1.reshape(B, C, 1)
        vec_2 = desc_2.reshape(B, C, 1)
        weight = torch.matmul(vec_1, vec_2.transpose(1, 2))
        weight = F.softmax(weight, dim=-1)
        w1 = torch.matmul(weight, vec_1).reshape(B, C, 1, 1)
        w2 = torch.matmul(weight.transpose(1, 2), vec_2).reshape(B, C, 1, 1)
        return (torch.sigmoid(w1), torch.sigmoid(w2))

    def forward(self, feat_1, feat_2):
        f1_aligned = self.proj_1(feat_1)
        f2_aligned = self.proj_2(feat_2)
        d1 = self.fc_1(self.global_pool(f1_aligned))
        d2 = self.fc_2(self.global_pool(f2_aligned))
        w1, w2 = self._channel_cross_attention(d1, d2)
        f1 = f1_aligned * w1
        f2 = f2_aligned * w2
        f_cat = torch.cat([f1, f2], dim=1)
        f_joint = self.joint_reduction(f_cat)
        p1, p2 = torch.split(f_joint, f_joint.shape[1] // 2, dim=1)
        out_split = torch.cat([self.branch3x3(p1), self.branch5x5(p2)], dim=1)
        mask = self.mask_fusion(out_split)
        f1_refined = f1 * mask + f1
        f2_refined = f2 * mask + f2
        out = self.final_conv(torch.cat([f1_refined, f2_refined], dim=1))
        return out
