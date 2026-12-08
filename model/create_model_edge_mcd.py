from .network_edge_mcd import Detectorv3
import torch
from torch import nn
import os
import torch.optim as optim
from .block.schedular import get_cosine_schedule_with_warmup
from .loss.focal_mcd import MultiClassFocalLoss
from .loss.dice import MultiClassDiceLoss

def get_model(opt, pretrained_backbones=True):
    return Detectorv3(n_class=opt.n_class, dropout_rate=opt.dropout_rate,
                      sam2_checkpoint=getattr(opt, 'sam2_checkpoint', None),
                      pretrained_backbones=pretrained_backbones)


class Model(nn.Module):

    def __init__(self, opt):
        super(Model, self).__init__()
        self.device = torch.device('cuda:%s' % opt.gpu_ids[0] if torch.cuda.is_available() else 'cpu')
        self.opt = opt
        self.save_dir = os.path.join(opt.checkpoint_dir, opt.name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.detector = get_model(opt)
        if opt.dataset == 'JLYHCD':
            mcd_alpha = torch.tensor([0.9, 1.5, 2.0, 1.2, 1.0, 1.0, 1.0, 1.3, 1.5]).to(self.device)
        elif opt.dataset == 'CropSCD':
            mcd_alpha = torch.tensor([0.8, 1.0, 1.4, 1.0, 1.1, 1.0, 1.5, 1.0, 1.0]).to(self.device)
        elif opt.dataset == 'SECOND':
            mcd_alpha = torch.tensor([0.8, 1.2, 1.2, 1.2, 1.0, 1.2, 1.5, 1.8, 2.0, 1.5, 2.0, 1.2, 1.5, 1.5, 1.0, 1.0, 1.2, 1.5, 1.8, 1.0, 0.1, 1.2, 1.8, 1.5, 1.5, 1.8, 1.5, 2.0, 2.0, 0.1, 1.5]).to(self.device)
        else:
            mcd_alpha = torch.ones(opt.n_class).to(self.device)
        self.mcd_focal = MultiClassFocalLoss(alpha=mcd_alpha, gamma=opt.gamma)
        self.mcd_dice = MultiClassDiceLoss(weight=mcd_alpha)
        self.optimizer = optim.AdamW(self.detector.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
        self.schedular = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=625 * opt.warmup_epochs, num_training_steps=625 * opt.num_epochs)
        if opt.load_pretrain:
            self.load_ckpt(self.detector, self.optimizer, opt.name, opt.backbone)
        self.detector.cuda()
        print('---------- Networks initialized -------------')

    def forward(self, x1, x2, label):
        pred, pred_p2, pred_p3, pred_p4, pred_p5 = self.detector(x1, x2)
        label = label.long()
        focal = self.mcd_focal(pred, label)
        dice = self.mcd_dice(pred, label)
        p2_loss = self.mcd_focal(pred_p2, label) * 0.5 + self.mcd_dice(pred_p2, label)
        p3_loss = self.mcd_focal(pred_p3, label) * 0.5 + self.mcd_dice(pred_p3, label)
        p4_loss = self.mcd_focal(pred_p4, label) * 0.5 + self.mcd_dice(pred_p4, label)
        p5_loss = self.mcd_focal(pred_p5, label) * 0.5 + self.mcd_dice(pred_p5, label)
        return (focal, dice, p2_loss, p3_loss, p4_loss, p5_loss)

    def inference(self, x1, x2):
        with torch.no_grad():
            pred = self.detector(x1, x2)[0]
        return pred


    def load_ckpt(self, network, optimizer, name, backbone):
        save_filename = '%s_%s_best.pth' % (name, backbone)
        save_path = os.path.join(self.save_dir, save_filename)
        if not os.path.isfile(save_path):
            print(f'{save_path} not exists yet!')
            raise FileNotFoundError(f"Checkpoint file '{save_filename}' must exist!")
        else:
            checkpoint = torch.load(save_path, map_location=self.device)
            network.load_state_dict(checkpoint['network'], strict=True)
            print(f'✅ Model weights loaded from {save_filename}')
            if optimizer is not None and 'optimizer' in checkpoint:
                ckpt_opt = checkpoint['optimizer']
                cur_opt = optimizer.state_dict()
                print('\n========== 🔍 Optimizer structure check ==========')
                print(f"Checkpoint param group count: {len(ckpt_opt['param_groups'])}")
                print(f"Current optimizer param group count: {len(cur_opt['param_groups'])}")
                for i, (ckpt_g, cur_g) in enumerate(zip(ckpt_opt['param_groups'], cur_opt['param_groups'])):
                    ckpt_ids = set(ckpt_g['params'])
                    cur_ids = set(cur_g['params'])
                    print(f'\n--- Group {i} ---')
                    print(f'Checkpoint group param count: {len(ckpt_ids)}')
                    print(f'Current optimizer group param count: {len(cur_ids)}')
                    missing = ckpt_ids - cur_ids
                    new = cur_ids - ckpt_ids
                    if missing:
                        print(f'⚠️ Missing {len(missing)} params from current model.')
                    if new:
                        print(f'⚠️ New {len(new)} params not in checkpoint.')
                    if not missing and (not new):
                        print('✅ Group matches.')
                print('==================================================\n')
                try:
                    optimizer.load_state_dict(ckpt_opt)
                    print('✅ Optimizer state loaded successfully.')
                except Exception as e:
                    print('❌ Optimizer load failed:', str(e))
                    print('You can check which group mismatched above.')
                    raise e

    def save_ckpt(self, network, optimizer, model_name, backbone):
        save_filename = '%s_%s_best.pth' % (model_name, backbone)
        save_path = os.path.join(self.save_dir, save_filename)
        torch.save({'network': network.cpu().state_dict(), 'optimizer': optimizer.state_dict()}, save_path)
        if torch.cuda.is_available():
            network.cuda()

    def save(self, model_name, backbone):
        self.save_ckpt(self.detector, self.optimizer, model_name, backbone)

    def name(self):
        return self.opt.name

def create_model(opt):
    model = Model(opt)
    print('model [%s] was created' % model.name())
    return model.cuda()
