from model.block.femc1 import DualCrossAttention
import torch
import torch.nn as nn


class ParallelStripBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.path1_conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(11, 1), padding=(5, 0), groups=dim)
        self.path1_conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(1, 11), padding=(0, 5), groups=dim)
        self.path1_conv1 = nn.Conv2d(dim, dim, 1)
        self.path2_conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim)
        self.path2_conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim)
        self.path2_conv1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        base_attn = self.conv0(x)
        attn1 = self.path1_conv_spatial1(base_attn)
        attn1 = self.path1_conv_spatial2(attn1)
        attn1 = self.path1_conv1(attn1)
        attn2 = self.path2_conv_spatial1(base_attn)
        attn2 = self.path2_conv_spatial2(attn2)
        attn2 = self.path2_conv1(attn2)
        out = x * attn1 + x * attn2 + x
        return out

class ReduceDWConvBlock(nn.Module):

    def __init__(self, in_channels, mid_channels, out_channels=None, kernel_size=3, padding=1):
        super(ReduceDWConvBlock, self).__init__()
        if out_channels is None:
            out_channels = mid_channels
        self.block = nn.Sequential(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True), nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel_size, padding=padding, groups=mid_channels, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True), nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)

class SEBlock(nn.Module):

    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(channel // reduction, channel, 1, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y

class FreMLP(nn.Module):

    def __init__(self, nc, expand=2):
        super(FreMLP, self).__init__()
        self.process1 = nn.Sequential(nn.Conv2d(nc, expand * nc, 1, 1, 0), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(expand * nc, nc, 1, 1, 0))
        self.ca = SEBlock(nc)
        self.norm = nn.GroupNorm(1, nc)

    def forward(self, x):
        _, _, H, W = x.shape
        x_freq = torch.fft.rfft2(x, norm='backward')
        mag = torch.abs(x_freq)
        pha = torch.angle(x_freq)
        mag = self.process1(mag)
        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out, s=(H, W), norm='backward')
        x_out = torch.tanh(x_out)
        ca = self.ca(x)
        out = x_out * ca
        out = out + x
        return out


class ChangeDetectionFusionModule(nn.Module):

    def __init__(self, in_channels):
        super(ChangeDetectionFusionModule, self).__init__()
        self.kc = ReduceDWConvBlock(in_channels * 2, in_channels, in_channels, 5, 2)
        self.strp1 = ParallelStripBlock(in_channels)
        self.fft = FreMLP(in_channels)
        self.cross = DualCrossAttention(in_channels, 32, 8)
        self.block1 = nn.Sequential(nn.Conv2d(in_channels * 2, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))

    def forward(self, x1, x2):
        diff = torch.abs(x1 - x2)
        diff_enhanced = self.fft(diff)
        out1 = x1 * diff_enhanced + x1
        out2 = x2 * diff_enhanced + x2
        otc = torch.cat([out1, out2], dim=1)
        otc1 = self.kc(otc)
        out11, out22 = self.cross(out1, out2, otc1)
        ot = torch.cat([out11, out22], dim=1)
        ott = self.block1(ot)
        ottt = self.strp1(ott)
        return ottt
