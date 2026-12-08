import torch.nn as nn

class EUCB_Clean(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.up_dwc = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=in_channels, bias=False), nn.BatchNorm2d(in_channels), nn.SiLU(inplace=True))
        self.pwc = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.up_dwc(x)
        x = self.pwc(x)
        return x
