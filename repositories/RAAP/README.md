<h2 align="center">
  <span style="color: rgb(24, 96, 90);">RAAP</span>: <span style="color: rgb(24, 96, 90);">R</span>etrieval-<span style="color: rgb(24, 96, 90);">A</span>ugmented <span style="color: rgb(24, 96, 90);">A</span>ffordance <span style="color: rgb(24, 96, 90);">P</span>rediction with Cross-Image Action Alignment
</h2>
<h4 align="center">Qiyuan Zhuang<sup>1</sup>, He-Yang Xu<sup>1</sup>, Yijun Wang<sup>1</sup>, Xin-Yang Zhao<sup>2</sup>, Yang-Yang Li<sup>2</sup>, Xiu-Shen Wei<sup>1,†</sup></h4>
<h4 align="center"><sup>1</sup>Southeast University, Nanjing, China &nbsp;&nbsp; <sup>2</sup>Nanjing University of Science and Technology, Nanjing, China</h4>
<h3 align="center"><strong>🎉 Accepted to ICRA 2026</strong></h3>

<h4 align = "center"> 
  <a href="https://watereand.github.io/raap.github.io/"><strong>Project Page</strong></a>
  |
  <a href=""><strong>arXiv</strong></a>
  
  
<div align=center>
    <img src="assets/imgs/teaser.png" width=100%>
</div>

## Installation

This code is tested on Python 3.10.0 on Ubuntu 22.04, with PyTorch 2.1.0+cu121:

```bash
conda create -n raap python=3.10
conda activate raap

# pytorch 2.1.0 with cuda 12.1
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
# Note: just install the torch version that matches your own cuda version

pip install -e vision/GroundedSAM/GroundingDINO
pip install -e vision/GroundedSAM/segment_anything
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -P assets/ckpts/
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth -P assets/ckpts/

pip install -r requirements.txt
```

## Quick Start

### Data

The default dataset is **included in this repository**: `datasets/droid_masked_images/` (per-task images, splits, and similarity JSONs) and `datasets/droid_masked_images_features.h5` (feature gallery for retrieval).

To use your own data, set `data_path` in `configs/config.yaml`.

### Training and Validation

By default, the model is trained on the task *“open the drawer.”* 
The task can be modified by adjusting ```task_filter``` in ```configs/config.yaml```.

Training:
```bash
python train_transformer.py --config configs/config.yaml
```

Validation:
```bash
python val_transformer.py --config configs/config.yaml
```

### Inference

Single image inference:
```bash
python inference.py --image demo/drawer.jpg --task open_the_drawer --enable-affordance --prompt "open drawer" --config configs/config.yaml
```

If `config.model.K == 0`, `--task` is optional and the model runs without retrieval:
```bash
python inference.py --image demo/drawer.jpg --config configs/config.yaml
```