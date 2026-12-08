from .backbone.sam2ft_v2_f import FusionBackbone_f
import torch.nn as nn
import torch.nn.functional as F
from .block.heads import GatedResidualUpHead
from .block.dsam import DSAM
from .block.femc import ChangeDetectionFusionModule
from .block.uplift import LocalAttender

class Detectorv3(nn.Module):

    def __init__(self, n_class, dropout_rate=0.1, sam2_checkpoint=None, pretrained_backbones=True):
        super().__init__()
        fpn_channels = 128
        self.backbone = FusionBackbone_f(lora_r=8, lora_alpha=16, out_channels=fpn_channels,
                                         sam2_checkpoint=sam2_checkpoint,
                                         pretrained_backbones=pretrained_backbones)
        self.p5_to_p4 = LocalAttender(fpn_channels, 9)
        self.p4_to_p3 = LocalAttender(fpn_channels, 9)
        self.p3_to_p2 = LocalAttender(fpn_channels, 5)
        self.diff_mdfm_p2 = ChangeDetectionFusionModule(128)
        self.diff_mdfm_p3 = ChangeDetectionFusionModule(128)
        self.diff_mdfm_p4 = ChangeDetectionFusionModule(128)
        self.diff_mdfm_p5 = ChangeDetectionFusionModule(128)
        self.dasm2 = DSAM(128)
        self.dasm3 = DSAM(128)
        self.dasm4 = DSAM(128)
        self.dasm5 = DSAM(128)
        self.n_class = n_class
        self.p5_head = nn.Conv2d(fpn_channels, self.n_class, 1)
        self.p4_head = nn.Conv2d(fpn_channels, self.n_class, 1)
        self.p3_head = nn.Conv2d(fpn_channels, self.n_class, 1)
        self.p2_head = nn.Conv2d(fpn_channels, self.n_class, 1)
        self.head = GatedResidualUpHead(fpn_channels, self.n_class, dropout_rate=dropout_rate)

    def forward(self, x1, x2):
        H, W = x1.shape[-2:]
        t1_c2, t1_c3, t1_c4, t1_c5 = self.backbone.forward(x1)
        t2_c2, t2_c3, t2_c4, t2_c5 = self.backbone.forward(x2)
        diff_p2 = self.diff_mdfm_p2(t1_c2, t2_c2)
        diff_p3 = self.diff_mdfm_p3(t1_c3, t2_c3)
        diff_p4 = self.diff_mdfm_p4(t1_c4, t2_c4)
        diff_p5 = self.diff_mdfm_p5(t1_c5, t2_c5)
        diff_p2 = self.dasm2(diff_p2)
        diff_p3 = self.dasm3(diff_p3)
        diff_p4 = self.dasm4(diff_p4)
        diff_p5 = self.dasm5(diff_p5)
        fea_p5 = diff_p5
        pred_p5 = self.p5_head(fea_p5)
        fea_p4 = self.p5_to_p4(fea_p5, diff_p4)
        pred_p4 = self.p4_head(fea_p4)
        fea_p3 = self.p4_to_p3(fea_p4, diff_p3)
        pred_p3 = self.p3_head(fea_p3)
        fea_p2 = self.p3_to_p2(fea_p3, diff_p2)
        pred_p2 = self.p2_head(fea_p2)
        pred = self.head(fea_p2)
        target_size = (H, W)
        pred = F.interpolate(pred, size=target_size, mode='bilinear', align_corners=False)
        pred_p2 = F.interpolate(pred_p2, size=target_size, mode='bilinear', align_corners=False)
        pred_p3 = F.interpolate(pred_p3, size=target_size, mode='bilinear', align_corners=False)
        pred_p4 = F.interpolate(pred_p4, size=target_size, mode='bilinear', align_corners=False)
        pred_p5 = F.interpolate(pred_p5, size=target_size, mode='bilinear', align_corners=False)
        return (pred, pred_p2, pred_p3, pred_p4, pred_p5)
