import torch.nn as nn
from model.backbone.mobilenetv2 import mobilenet_v2
from model.backbone.sam2ft import SAM2Backboneft
from model.block.femmm import UltimateFeatureEnhancement

class FusionBackbone_f(nn.Module):

    def __init__(self, lora_r=8, lora_alpha=16, out_channels=128, sam2_checkpoint=None, pretrained_backbones=True):
        super(FusionBackbone_f, self).__init__()
        self.sam2_backbone = SAM2Backboneft(ckpt_path=sam2_checkpoint, lora_r=lora_r, lora_alpha=lora_alpha)
        self.mobilenet_backbone = mobilenet_v2(pretrained=pretrained_backbones)
        mb_channels = [24, 32, 96, 320]
        sam_channels = [96, 192, 384, 768]
        self.fuse_stages = nn.ModuleList([UltimateFeatureEnhancement(in_channels_1=mb_channels[i], in_channels_2=sam_channels[i], out_channels=out_channels) for i in range(4)])

    def forward(self, x):
        sam_feats = self.sam2_backbone(x)
        mb_all_feats = self.mobilenet_backbone(x)
        mb_feats = mb_all_feats[1:5]
        fused_outputs = []
        for i in range(4):
            f_mb = mb_feats[i]
            f_sam = sam_feats[i]
            f_out = self.fuse_stages[i](f_mb, f_sam)
            fused_outputs.append(f_out)
        return fused_outputs
