import os
import sys
import torch.nn as nn
SAM2_PATH = os.path.join(os.path.dirname(__file__), 'sam2main')
SAM2_CONFIG = os.path.join(SAM2_PATH, 'sam2', 'configs', 'sam2.1', 'sam2.1_hiera_s.yaml')
if SAM2_PATH not in sys.path:
    sys.path.insert(0, SAM2_PATH)
from model.backbone.sam2main.sam2.build_sam import build_sam2
from model.backbone.lora import Linear

class SAM2Backboneft(nn.Module):

    def __init__(self, config_file=SAM2_CONFIG, ckpt_path=None, device='cuda', mode='eval', lora_r=8, lora_alpha=16):
        super().__init__()
        self.model = build_sam2(config_file=config_file, ckpt_path=ckpt_path, device=device, mode=mode)
        self._inject_lora(r=lora_r, alpha=lora_alpha)

    def _inject_lora(self, r, alpha):
        for param in self.model.parameters():
            param.requires_grad = False
        for name, module in self.model.image_encoder.trunk.named_modules():
            if 'attn.qkv' in name and isinstance(module, nn.Linear):
                new_module = Linear(in_features=module.in_features, out_features=module.out_features, r=r, lora_alpha=alpha, merge_weights=False).to(module.weight.device)
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
                parent_name = name.rsplit('.', 1)[0]
                child_name = name.rsplit('.', 1)[-1]
                parent_module = self.model.image_encoder.trunk.get_submodule(parent_name)
                setattr(parent_module, child_name, new_module)
        print(f'✅ LoRA 旁路注入完成 (r={r}, alpha={alpha})')

    def forward(self, x):
        feats = self.model.image_encoder.trunk(x)
        return feats
