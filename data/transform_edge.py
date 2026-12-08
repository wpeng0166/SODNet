import random
import numpy as np
import torchvision.transforms.functional as TF
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image

class Transforms(object):

    def __init__(self, input_size=256, temporal_swap=True, reverse_labels=None):
        self.input_size = input_size
        self.temporal_swap = temporal_swap
        self.reverse_labels = reverse_labels

    def __call__(self, _data):
        img1, img2, cd_label = (_data['img1'], _data['img2'], _data['cd_label'])
        if random.random() < 0.5 and self.temporal_swap:
            img1_, img1 = (img1, img2)
            img2 = img1_
            if self.reverse_labels is not None:
                cd_label = Image.fromarray(self.reverse_labels[np.asarray(cd_label)])
        if random.random() < 0.5:
            img1 = TF.hflip(img1)
            img2 = TF.hflip(img2)
            cd_label = TF.hflip(cd_label)
        if random.random() < 0.5:
            img1 = TF.vflip(img1)
            img2 = TF.vflip(img2)
            cd_label = TF.vflip(cd_label)
        if random.random() < 0.5:
            angles = [90, 180, 270]
            angle = random.choice(angles)
            img1 = TF.rotate(img1, angle)
            img2 = TF.rotate(img2, angle)
            cd_label = TF.rotate(cd_label, angle)
        if random.random() < 0.5:
            i, j, h, w = transforms.RandomResizedCrop(size=(self.input_size, self.input_size)).get_params(img=img1, scale=[0.333, 1.0], ratio=[0.75, 1.333])
            img1 = TF.resized_crop(img1, i, j, h, w, size=(self.input_size, self.input_size), interpolation=InterpolationMode.BILINEAR)
            img2 = TF.resized_crop(img2, i, j, h, w, size=(self.input_size, self.input_size), interpolation=InterpolationMode.BILINEAR)
            cd_label = TF.resized_crop(cd_label, i, j, h, w, size=(self.input_size, self.input_size), interpolation=InterpolationMode.NEAREST)
        return {'img1': img1, 'img2': img2, 'cd_label': cd_label}
