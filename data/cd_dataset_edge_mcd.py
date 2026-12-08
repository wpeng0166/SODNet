from .transform_edge import Transforms
import numpy as np
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
SECOND_REVERSE_LABELS = np.arange(256, dtype=np.uint8)
for forward_id, reverse_id in ((1, 6), (2, 11), (3, 16), (4, 21), (5, 26), (7, 12), (8, 17), (9, 22), (10, 27), (13, 18), (14, 23), (15, 28), (19, 24), (20, 29), (25, 30)):
    SECOND_REVERSE_LABELS[forward_id], SECOND_REVERSE_LABELS[reverse_id] = (reverse_id, forward_id)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)

def make_dataset(dir):
    img_paths = []
    names = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            path = os.path.join(root, fname)
            img_paths.append(path)
            names.append(fname)
    return (img_paths, names)

class Load_Dataset(Dataset):

    def __init__(self, opt):
        super(Load_Dataset, self).__init__()
        self.opt = opt
        self.dir1 = os.path.join(opt.dataroot, opt.dataset, opt.phase, 'A')
        self.t1_paths, self.fnames = sorted(make_dataset(self.dir1))
        self.dir2 = os.path.join(opt.dataroot, opt.dataset, opt.phase, 'B')
        self.t2_paths, _ = sorted(make_dataset(self.dir2))
        self.dir_label = os.path.join(opt.dataroot, opt.dataset, opt.phase, 'label_mcd')
        self.label_paths, _ = sorted(make_dataset(self.dir_label))
        self.dataset_size = len(self.t1_paths)
        self.normalize = transforms.Compose([transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        self.is_train = opt.phase == 'train'
        reverse_labels = None
        if self.is_train and opt.dataset == 'SECOND':
            reverse_labels = SECOND_REVERSE_LABELS
        elif self.is_train and opt.dataset == 'JLYHCD':
            reverse_labels = np.arange(256, dtype=np.uint8)
            reverse_labels[:9] = (0, 5, 6, 7, 8, 1, 2, 3, 4)
        self.transform = transforms.Compose([Transforms(input_size=self.opt.input_size, temporal_swap=reverse_labels is not None, reverse_labels=reverse_labels)])
        self.to_tensor = transforms.Compose([transforms.ToTensor()])

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, index):
        fname = self.fnames[index]
        img1 = Image.open(self.t1_paths[index]).convert('RGB')
        img2 = Image.open(self.t2_paths[index]).convert('RGB')
        label_np = np.array(Image.open(self.label_paths[index]).convert('L'))
        cd_label = Image.fromarray(label_np)
        new_size = (self.opt.input_size, self.opt.input_size)
        resize = transforms.Resize(new_size)
        img1 = resize(img1)
        img2 = resize(img2)
        cd_label = cd_label.resize(new_size, Image.NEAREST)
        if self.is_train:
            _data = self.transform({'img1': img1, 'img2': img2, 'cd_label': cd_label})
            img1, img2, cd_label = (_data['img1'], _data['img2'], _data['cd_label'])
        img1 = self.to_tensor(img1)
        img2 = self.to_tensor(img2)
        img1 = self.normalize(img1)
        img2 = self.normalize(img2)
        cd_label = torch.from_numpy(np.array(cd_label, dtype=np.uint8)).long()
        return {'img1': img1, 'img2': img2, 'cd_label': cd_label, 'fname': fname}

class DataLoader(object):

    def __init__(self, opt):
        self.dataset = Load_Dataset(opt)
        seed = getattr(opt, 'seed', 63)
        g = torch.Generator()
        g.manual_seed(seed)
        self.dataloader = torch.utils.data.DataLoader(self.dataset, batch_size=opt.batch_size, shuffle=opt.phase == 'train', pin_memory=True, drop_last=opt.phase == 'train', num_workers=int(opt.num_workers), worker_init_fn=seed_worker, generator=g)

    def load_data(self):
        return self.dataloader

    def __len__(self):
        return len(self.dataset)
