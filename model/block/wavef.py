import torch
import torch.nn as nn
import torch.nn.functional as F
from model.block.wave import DWT_2D, IDWT_2D


class waveFusion(nn.Module):

    def __init__(self, in_channels, wave):
        super(waveFusion, self).__init__()
        self.dwt = DWT_2D(wave)
        self.low = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, bias=False), nn.BatchNorm2d(in_channels), nn.GELU())
        self.proj1 = nn.Sequential(nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, padding=0, bias=False), nn.BatchNorm2d(in_channels), nn.GELU())
        self.idwt = IDWT_2D(wave)
        self.conv_lh = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=(1, 5), padding=(0, 2), groups=in_channels, bias=False), nn.BatchNorm2d(in_channels), nn.GELU(), nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False), nn.BatchNorm2d(in_channels), nn.GELU())
        self.conv_hl = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=(5, 1), padding=(2, 0), groups=in_channels, bias=False), nn.BatchNorm2d(in_channels), nn.GELU(), nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False), nn.BatchNorm2d(in_channels), nn.GELU())
        self.conv_hh_h = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=(1, 5), padding=(0, 2), groups=in_channels, bias=False), nn.BatchNorm2d(in_channels))
        self.conv_hh_v = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=(5, 1), padding=(2, 0), groups=in_channels, bias=False), nn.BatchNorm2d(in_channels))
        self.conv_hh_pw = nn.Sequential(nn.GELU(), nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False), nn.BatchNorm2d(in_channels), nn.GELU())

    def forward(self, x2, x1):
        b, c, h, w = x1.shape
        x_dwt = self.dwt(x1)
        ll, lh, hl, hh = x_dwt.split(c, 1)
        b1, c1, h1, w1 = ll.shape
        b2, c2, h2, w2 = x2.shape
        if h1 != h2:
            x2 = F.pad(x2, (0, 0, 1, 0), 'constant', 0)
        low = torch.cat([ll, x2], 1)
        low = self.proj1(low)
        lowf = self.low(low) + ll
        lh_e = self.conv_lh(lh)
        hl_e = self.conv_hl(hl)
        hh_parallel = self.conv_hh_h(hh) + self.conv_hh_v(hh)
        hh_e = self.conv_hh_pw(hh_parallel)
        all = torch.cat([lowf, lh_e, hl_e, hh_e], 1)
        out_idwt = self.idwt(all)
        out = out_idwt + x1
        return out
