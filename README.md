# SODNet: SAM-Driven Orthogonal Decoupled Network with Spatial-Frequency Aggregation for Remote Sensing Semantic Change Detection

**Authors:** Peng Wang, Haoran Wang, Hao Bai, Qingzhan Zhao, Zhiming Fang, and Yuchen Zheng

## Introduction

SODNet is a remote sensing semantic change detection network. It combines SAM 2 and MobileNetV2 with spatial and frequency modeling to identify land cover transitions between two images.

## Environment

Python 3.8, PyTorch 2.1.0, torchvision 0.16.0, and CUDA 11.8.

```bash
conda create -n sodnet python=3.8 -y
conda activate sodnet
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset Preparation

Download: [SECOND-CD](https://drive.google.com/file/d/1VtbILKRXAq2drwOumYBQ27q0S6f81JLT/view?usp=sharing) | [JLYH-CD](https://drive.google.com/file/d/16JtPmf1orEQBH47Q7sa_Q0wxTFeua90f/view?usp=sharing) | [CropSCD](https://drive.google.com/file/d/1B4lJXDbhiSkuQ9cb-3JkK2YkkAXGkwWS/view?usp=sharing)

Place `SECOND`, `JLYHCD`, and `CropSCD` under the same data directory. Each dataset follows this layout:

```text
DATA_ROOT/
`-- DATASET_NAME/
    |-- train/
    |   |-- A/
    |   |-- B/
    |   `-- label_mcd/
    `-- test/
        |-- A/
        |-- B/
        `-- label_mcd/
```

`A` and `B` contain the two dates of imagery. `label_mcd` contains the semantic change masks.

## Training

Download [`sam2.1_hiera_small.pt`](https://github.com/facebookresearch/sam2#download-checkpoints) and set the paths below.

```bash
DATA_ROOT=/path/to/data
SAM2_WEIGHTS=/path/to/sam2.1_hiera_small.pt

python train_edge_mcd.py --dataset SECOND --name SECOND --dataroot "$DATA_ROOT" --sam2_checkpoint "$SAM2_WEIGHTS" --gpu_ids 0
python train_edge_mcd.py --dataset JLYHCD --name JLYHCD --dataroot "$DATA_ROOT" --sam2_checkpoint "$SAM2_WEIGHTS" --gpu_ids 0
python train_edge_mcd.py --dataset CropSCD --name CropSCD --dataroot "$DATA_ROOT" --sam2_checkpoint "$SAM2_WEIGHTS" --gpu_ids 0
```

## Testing

Use the trained SODNet checkpoint for the corresponding dataset. Checkpoints are not included in this repository.

```bash
DATA_ROOT=/path/to/data

python test_edge_mcd.py --dataset SECOND --dataroot "$DATA_ROOT" --gpu_ids 0 --weights checkpoints/SECOND/SECOND_sam2ft_mbv2_f_best.pth
python test_edge_mcd.py --dataset JLYHCD --dataroot "$DATA_ROOT" --gpu_ids 0 --weights checkpoints/JLYHCD/JLYHCD_sam2ft_mbv2_f_best.pth
python test_edge_mcd.py --dataset CropSCD --dataroot "$DATA_ROOT" --gpu_ids 0 --weights checkpoints/CropSCD/CropSCD_sam2ft_mbv2_f_best.pth
```

## Acknowledgments

The bundled [SAM 2](https://github.com/facebookresearch/sam2) code retains its [original license](model/backbone/sam2main/LICENSE).
