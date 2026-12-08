import torch
import torch.nn as nn
import torch.nn.functional as F
from .wavef import waveFusion
from .eucbeh import EUCB_Clean
from .hwcnn import OrthogonalFormer

def residual_auto(x1, x2):
    s1 = x1.shape[1]
    s2 = x2.shape[1]
    if s1 == s2:
        return x1 + x2
    elif s1 > s2:
        s = x2.shape[1]
        xr = x1[:, :s, :, :]
        return xr + x2
    else:
        s = x1.shape[1]
        pad = torch.zeros_like(x2)
        pad[:, :s, :, :] = x1
        return pad + x2

class LocalAttender(nn.Module):

    def __init__(self, in_channels, num_connected=5, conv_res=True, low_mem=False):
        super().__init__()
        self.in_channels = in_channels
        self.num_connected = num_connected
        if self.num_connected == 5:
            self.offsets = [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)]
            self.pn = 1
        elif self.num_connected == 9:
            self.offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
            self.pn = 1
        elif self.num_connected == 13:
            self.offsets = [(-2, 0), (-1, -1), (-1, 0), (-1, 1), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0)]
            self.pn = 2
        elif self.num_connected == 17:
            self.offsets = [(-2, -2), (-2, 0), (-2, 2), (-1, -1), (-1, 0), (-1, 1), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, -2), (2, 0), (2, 2)]
            self.pn = 2
        elif self.num_connected == 25:
            self.offsets = [(-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2)]
            self.pn = 2
        else:
            print('ERROR: LocalAttender invalid num_connected')
            exit(-1)
        self.conv1 = nn.Conv2d(in_channels, num_connected, kernel_size=1)
        self.conv_res = conv_res
        self.pad = nn.ReplicationPad2d(self.pn)
        self.low_mem = low_mem
        self.selfattn = OrthogonalFormer(dim=in_channels)
        self.wavef = waveFusion(in_channels, wave='haar')
        self.eup = EUCB_Clean(in_channels, in_channels)
        self.enhance_conv = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(in_channels), nn.SiLU(inplace=True))


    def make_offsets(self, x):
        H = x.shape[2]
        W = x.shape[3]
        x = self.pad(x)
        x_all = []
        for off in self.offsets:
            off_0, off_1 = off
            x_off = x[:, :, self.pn + off_0:self.pn + off_0 + H, self.pn + off_1:self.pn + off_1 + W]
            x_all.append(x_off)
        x = torch.stack(x_all, dim=2)
        return x

    def forward(self, value, guide):
        x2 = guide
        guide = self.wavef(value, guide)
        x = value
        x = self.selfattn(x)
        x_up = self.eup(x)
        B = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        att = self.conv1(guide)
        if self.conv_res:
            att = residual_auto(guide, att)
        D = att.shape[1]
        H_out = att.shape[2]
        W_out = att.shape[3]
        I = att.shape[2] // x.shape[2]
        assert I * x.shape[2] == att.shape[2]
        assert I * x.shape[3] == att.shape[3]
        x = self.make_offsets(x)
        x = torch.unsqueeze(x, dim=4)
        x = torch.unsqueeze(x, dim=6)
        att = F.softmax(att, dim=1)
        att = torch.reshape(att, [B, D, H, I, W, I])
        att = torch.unsqueeze(att, dim=1)
        if not self.low_mem:
            res = x * att
            res = torch.sum(res, dim=2)
            res = res.reshape([B, C, H_out, W_out])
        else:
            res = torch.zeros([B, C, H_out, W_out]).to(x.device)
            for d in range(self.num_connected):
                x_d = x[:, :, d, :, :, :, :]
                att_d = att[:, :, d, :, :, :, :]
                res_d = x_d * att_d
                res_d = res_d.reshape([B, C, H_out, W_out])
                res += res_d
        fused = x_up + res
        enhanced = self.enhance_conv(fused)
        final_out = enhanced + x_up
        return final_out + x2
