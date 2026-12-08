from itertools import islice
from pathlib import Path

from PIL import Image
from tqdm import tqdm
import torch

from data.cd_dataset_edge_mcd import DataLoader
from model.create_model_edge_mcd import get_model
from option_edge_mcd import Options
from util.metric_tool import ConfuseMatrixMeter
from train_edge_mcd import setup_seed


def get_palette(n_class, dataset_name=''):
    if dataset_name == 'JLYHCD':
        palette = [0, 0, 0, 0, 255, 255, 0, 255, 0, 255, 0, 0, 0, 0, 255, 34, 139, 34, 0, 165, 255, 128, 128, 128, 19, 69, 139]
    elif dataset_name == 'CropSCD':
        palette = [0, 0, 0, 0, 0, 255, 0, 75, 0, 0, 135, 0, 0, 255, 0, 150, 50, 50, 0, 255, 255, 255, 0, 0, 255, 190, 0]
    elif dataset_name == 'SECOND' or n_class == 31:
        palette = [0, 0, 0, 255, 0, 0, 65, 105, 225, 50, 205, 50, 255, 165, 0, 148, 0, 211, 0, 128, 128, 255, 105, 180, 255, 215, 0, 139, 69, 19, 135, 206, 235, 107, 142, 35, 230, 230, 250, 127, 255, 212, 128, 0, 0, 245, 245, 220, 255, 255, 0, 0, 0, 128, 127, 255, 0, 106, 90, 205, 255, 127, 80, 112, 128, 144, 245, 255, 250, 199, 21, 133, 0, 255, 255, 250, 128, 114, 210, 105, 30, 152, 251, 152, 75, 0, 130, 192, 192, 192, 255, 0, 255]
    else:
        palette = []
        for i in range(n_class):
            palette.extend([i * (255 // n_class)] * 3)
    palette += [0] * (768 - len(palette))
    return palette


def class_names(opt):
    if opt.dataset == 'JLYHCD':
        class_names = ['未变化', '耕地→道路', '耕地→林草', '耕地→建筑', '耕地→其他', '道路→耕地', '林草→耕地', '建筑→耕地', '其他→耕地']
    elif opt.dataset == 'CropSCD':
        class_names = ['未变化 (Unchanged)', '农田 → 水体 (Water)', '农田 → 林地 (Forest)', '农田 → 种植园 (Plantation)', '农田 → 草地 (Grassland)', '农田 → 不透水面 (Imp. Surf.)', '农田 → 道路 (Road)', '农田 → 温室 (Greenhouse)', '农田 → 裸土 (Bare Soil)']
    elif opt.dataset == 'SECOND' or opt.n_class == 31:
        class_names = ['无变化', '无植被地表->树木', '无植被地表->低矮植被', '无植被地表->水体', '无植被地表->建筑物', '无植被地表->游乐场', '树木->无植被地表', '树木->低矮植被', '树木->水体', '树木->建筑物', '树木->游乐场', '低矮植被->无植被地表', '低矮植被->树木', '低矮植被->水体', '低矮植被->建筑物', '低矮植被->游乐场', '水体->无植被地表', '水体->树木', '水体->低矮植被', '水体->建筑物', '水体->游乐场', '建筑物->无植被地表', '建筑物->树木', '建筑物->低矮植被', '建筑物->水体', '建筑物->游乐场', '游乐场->无植被地表', '游乐场->树木', '游乐场->低矮植被', '游乐场->水体', '游乐场->建筑物']
    else:
        class_names = [f'Class_{i}' for i in range(opt.n_class)]
    return class_names


def main():
    opt = Options().parse(phase='test')
    setup_seed(63)
    detector = get_model(opt, pretrained_backbones=False).to(opt.device)
    checkpoint = torch.load(opt.weights, map_location='cpu', weights_only=True)
    detector.load_state_dict(checkpoint.get('network', checkpoint), strict=True)
    del checkpoint
    print('STRICT_CHECKPOINT_LOAD_OK', flush=True)
    detector.eval()

    output = opt.vis_dir
    if output is not None:
        output = output.resolve()
        project = Path(__file__).resolve().parent
        if output == project or project in output.parents:
            raise ValueError('Choose an image output directory outside the source tree')
        output.mkdir(parents=True, exist_ok=False)
        palette = get_palette(opt.n_class, opt.dataset)

    metric = ConfuseMatrixMeter(n_class=opt.n_class)
    data = DataLoader(opt).load_data()
    stream = islice(data, opt.max_batches) if opt.max_batches else tqdm(data)
    count = 0
    with torch.no_grad():
        for batch in stream:
            pred = detector(batch['img1'].to(opt.device), batch['img2'].to(opt.device))[0]
            expected = (len(batch['fname']), opt.n_class, *batch['cd_label'].shape[-2:])
            if pred.shape != expected or not torch.isfinite(pred).all().item():
                raise RuntimeError(f'Unexpected model output: {tuple(pred.shape)}, expected {expected}')
            count += 1
            if opt.max_batches:
                print(f'INFERENCE_OK batch={count} image={batch["fname"][0]} logits={tuple(pred.shape)}', flush=True)
                continue
            ids = pred.argmax(dim=1).cpu().numpy()
            metric.update_cm(pr=ids, gt=batch['cd_label'].numpy())
            if output is not None:
                for name, mask in zip(batch['fname'], ids):
                    image = Image.fromarray(mask.astype('uint8'), mode='P')
                    image.putpalette(palette)
                    image.save(output / Path(name).name)
    if count == 0:
        raise RuntimeError('No test batches found')
    if opt.max_batches:
        print(f'SMOKE_OK batches={count} images_saved=0', flush=True)
        return
    scores = metric.get_scores()
    axes = ('precision', 'recall', 'F1', 'iou')
    names = class_names(opt)
    per_class = [[scores.get(f'{metric}_{i}', 0) for metric in axes] for i in range(opt.n_class)]
    count_classes = 29 if opt.dataset == 'SECOND' else opt.n_class
    metrics = [sum(column) / count_classes for column in zip(*per_class)]
    print(f'Overall Accuracy: {100 * scores["acc"]:.3f}%')
    print(' | '.join(f'{key}: {100 * value:.3f}%' for key, value in zip(('mPre', 'mRecall', 'mF1', 'mIoU'), metrics)))
    for name, values in zip(names, per_class):
        print(name, ' | '.join(f'{100 * v:.3f}%' for v in values))


if __name__ == '__main__':
    main()
