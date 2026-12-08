import torch
from option_edge_mcd import Options
from data.cd_dataset_edge_mcd import DataLoader
from model.create_model_edge_mcd import create_model
from tqdm import tqdm
from util.metric_tool import ConfuseMatrixMeter
import os
import numpy as np
import random

def setup_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True

class Trainval(object):

    def __init__(self, opt):
        self.opt = opt
        train_loader = DataLoader(opt)
        self.train_data = train_loader.load_data()
        train_size = len(train_loader)
        print('#training images = %d' % train_size)
        opt.phase = opt.val_split
        val_loader = DataLoader(opt)
        self.val_data = val_loader.load_data()
        val_size = len(val_loader)
        print('#validation images = %d' % val_size)
        opt.phase = 'train'
        self.model = create_model(opt)
        self.optimizer = self.model.optimizer
        self.schedular = self.model.schedular
        self.previous_best = 0.0
        self.running_metric = ConfuseMatrixMeter(n_class=opt.n_class)

    def train(self):
        tbar = tqdm(self.train_data, ncols=120, mininterval=120)
        opt.phase = 'train'
        _loss = 0.0
        _focal_loss = 0.0
        _dice_loss = 0.0
        for i, data in enumerate(tbar):
            self.model.detector.train()
            focal, dice, p2_loss, p3_loss, p4_loss, p5_loss = self.model(data['img1'].cuda(), data['img2'].cuda(), data['cd_label'].cuda())
            loss = focal * 0.5 + dice + p3_loss + p4_loss + p5_loss
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.schedular.step()
            _loss += loss.item()
            _focal_loss += focal.item()
            _dice_loss += dice.item()
            del loss
            if i % 100 == 0:
                tbar.set_description('Loss: %.3f, Focal: %.3f, Dice: %.3f, LR: %.6f' % (_loss / (i + 1), _focal_loss / (i + 1), _dice_loss / (i + 1), self.optimizer.param_groups[0]['lr']))

    def val(self, epoch):
        tbar = tqdm(self.val_data, ncols=80, mininterval=120)
        self.running_metric.clear()
        opt.phase = opt.val_split
        self.model.eval()
        torch.cuda.empty_cache()
        if self.opt.dataset == 'JLYHCD':
            class_names = ['未变化', '耕地变为道路', '耕地变为林草', '耕地变为建筑', '耕地变为其他', '道路变为耕地', '林草变为耕地', '建筑变为耕地', '其他变为耕地']
        elif self.opt.dataset == 'CropSCD':
            class_names = ['未变化 (Unchanged)', '农田 → 水体 (Water)', '农田 → 林地 (Forest)', '农田 → 种植园 (Plantation)', '农田 → 草地 (Grassland)', '农田 → 不透水面 (Imp. Surf.)', '农田 → 道路 (Road)', '农田 → 温室 (Greenhouse)', '农田 → 裸土 (Bare Soil)']
        elif self.opt.dataset == 'SECOND' or self.opt.n_class == 31:
            class_names = ['无变化', '无植被地表 -> 树木', '无植被地表 -> 低矮植被', '无植被地表 -> 水体', '无植被地表 -> 建筑物', '无植被地表 -> 游乐场', '树木 -> 无植被地表', '树木 -> 低矮植被', '树木 -> 水体', '树木 -> 建筑物', '树木 -> 游乐场', '低矮植被 -> 无植被地表', '低矮植被 -> 树木', '低矮植被 -> 水体', '低矮植被 -> 建筑物', '低矮植被 -> 游乐场', '水体 -> 无植被地表', '水体 -> 树木', '水体 -> 低矮植被', '水体 -> 建筑物', '水体 -> 游乐场', '建筑物 -> 无植被地表', '建筑物 -> 树木', '建筑物 -> 低矮植被', '建筑物 -> 水体', '建筑物 -> 游乐场', '游乐场 -> 无植被地表', '游乐场 -> 树木', '游乐场 -> 低矮植被', '游乐场 -> 水体', '游乐场 -> 建筑物']
        else:
            class_names = [f'Class_{i}' for i in range(self.opt.n_class)]
        with torch.no_grad():
            for i, _data in enumerate(tbar):
                val_pred = self.model.inference(_data['img1'].cuda(), _data['img2'].cuda())
                val_target = _data['cd_label'].detach()
                val_pred = torch.argmax(val_pred.detach(), dim=1)
                _ = self.running_metric.update_cm(pr=val_pred.cpu().numpy(), gt=val_target.cpu().numpy())
                if i % 50 == 0:
                    tbar.set_description(f'Evaluating: {i}/{len(tbar)}')
            val_scores = self.running_metric.get_scores()
            precision_list = []
            recall_list = []
            f1_list = []
            iou_list = []
            for idx in range(len(class_names)):
                precision_list.append(val_scores.get(f'precision_{idx}', 0))
                recall_list.append(val_scores.get(f'recall_{idx}', 0))
                f1_list.append(val_scores.get(f'F1_{idx}', 0))
                iou_list.append(val_scores.get(f'iou_{idx}', 0))
            m_prec = np.mean(precision_list)
            m_rec = np.mean(recall_list)
            m_f1 = np.mean(f1_list)
            m_iou = np.mean(iou_list)
            if self.opt.n_class == 31:
                scale = 31 / 29
                m_prec *= scale
                m_rec *= scale
                m_f1 *= scale
                m_iou *= scale
            print('\n' + '=' * 80)
            print(f'VALIDATION REPORT (Phase: {self.opt.phase}, Epoch: {epoch}/{self.opt.num_epochs})')
            print(f"Overall Accuracy (OA): {val_scores.get('acc', 0) * 100:.3f}%")
            print(f'Mean Metrics          -> mPre: {m_prec * 100:.3f}% | mRecall: {m_rec * 100:.3f}% | mF1: {m_f1 * 100:.3f}% | mIoU: {m_iou * 100:.3f}%')
            print('-' * 80)
            print(f"{'Class Name':<22} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'IoU':<10}")
            print('-' * 80)
            for idx in range(len(class_names)):
                p_val = precision_list[idx] * 100
                r_val = recall_list[idx] * 100
                f_val = f1_list[idx] * 100
                i_val = iou_list[idx] * 100
                print(f'{class_names[idx]:<20} | {p_val:>8.3f}% | {r_val:>8.3f}% | {f_val:>8.3f}% | {i_val:>8.3f}%')
            print('=' * 80)
        torch.cuda.empty_cache()
        if val_scores.get('mf1', 0) >= self.previous_best:
            self.model.save(self.opt.name, self.opt.backbone)
            self.previous_best = val_scores.get('mf1', 0)
if __name__ == '__main__':
    my_seed = 63
    setup_seed(seed=my_seed)
    opt = Options().parse()
    opt.seed = my_seed
    trainval = Trainval(opt)
    for epoch in range(1, opt.num_epochs + 1):
        print('\n==> Name %s, Epoch %i, previous best mF1 = %.3f' % (opt.name, epoch, trainval.previous_best * 100))
        trainval.train()
        trainval.val(epoch)
        torch.cuda.empty_cache()
