import argparse
from pathlib import Path
import torch


PRESETS = {'SECOND': (31, 512, 4), 'JLYHCD': (9, 256, 16), 'CropSCD': (9, 512, 4)}


class Options:
    def parse(self, phase='train'):
        parser = argparse.ArgumentParser(description=f'SODNet {phase}')
        parser.add_argument('--dataroot', required=True, type=Path)
        parser.add_argument('--dataset', choices=PRESETS, default='SECOND')
        parser.add_argument('--name', default=None)
        parser.add_argument('--gpu_ids', type=int, default=0, help='CUDA device index')
        parser.add_argument('--num_workers', type=int, default=4)
        parser.add_argument('--input_size', type=int)
        parser.add_argument('--n_class', type=int)
        parser.add_argument('--dropout_rate', type=float, default=0.1)
        if phase == 'train':
            parser.add_argument('--sam2_checkpoint', required=True, type=Path, help='Official SAM 2.1 Hiera Small checkpoint')
            parser.add_argument('--batch_size', type=int)
            parser.add_argument('--num_epochs', type=int, default=200)
            parser.add_argument('--warmup_epochs', type=int, default=20)
            parser.add_argument('--lr', type=float, default=5e-4)
            parser.add_argument('--weight_decay', type=float, default=5e-4)
            parser.add_argument('--gamma', type=float, default=4)
            parser.add_argument('--checkpoint_dir', default='checkpoints')
            parser.add_argument('--load_pretrain', action='store_true', help='Load the existing checkpoint for this run')
            parser.add_argument('--val_split', default='test', choices=('val', 'test'))
        else:
            parser.add_argument('--weights', required=True, type=Path, help='Trained SODNet checkpoint')
            parser.add_argument('--test_batch_size', type=int, default=1)
            parser.add_argument('--max_batches', type=int, default=0, help='Smoke test only; no dataset scores')
            parser.add_argument('--vis_dir', type=Path, help='Optional new directory outside the project for colored predictions')
        opt = parser.parse_args()
        n_class, input_size, batch_size = PRESETS[opt.dataset]
        opt.n_class = n_class if opt.n_class is None else opt.n_class
        opt.input_size = input_size if opt.input_size is None else opt.input_size
        if opt.n_class != n_class or opt.input_size <= 0:
            parser.error('Invalid class count or input size for the selected dataset')
        if phase == 'train':
            opt.batch_size = batch_size if opt.batch_size is None else opt.batch_size
            if not opt.sam2_checkpoint.is_file():
                parser.error(f'SAM 2.1 checkpoint not found: {opt.sam2_checkpoint}')
        else:
            opt.batch_size = opt.test_batch_size
            if opt.max_batches < 0 or (opt.max_batches and opt.vis_dir):
                parser.error('Smoke tests cannot save images; --max_batches must be nonnegative')
        if opt.batch_size <= 0 or opt.num_workers < 0:
            parser.error('Invalid batch size or worker count')
        if not torch.cuda.is_available() or not 0 <= opt.gpu_ids < torch.cuda.device_count():
            parser.error('Choose an available CUDA device')
        torch.cuda.set_device(opt.gpu_ids)
        opt.device = torch.device(f'cuda:{opt.gpu_ids}')
        opt.gpu_ids = [opt.gpu_ids]
        opt.backbone = 'sam2ft_mbv2_f'
        opt.name = opt.name or f'{opt.dataset}_sodnet'
        opt.phase = phase
        return opt
