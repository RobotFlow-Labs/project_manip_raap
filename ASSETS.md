# MANIP-RAAP — Asset Manifest

## Paper
- Title: RAAP: Retrieval-Augmented Affordance Prediction with Cross-Image Action Alignment
- ArXiv: 2603.29419
- Authors: Qiyuan Zhuang, He-Yang Xu, Yijun Wang, Xin-Yang Zhao, Yang-Yang Li, Xiu-Shen Wei
- Local PDF: `papers/2603.29419_RAAP.pdf`
- Reference repo: `repositories/RAAP/`

## Status: ALMOST

Rationale: the paper PDF, reference code, cleaned subset dataset, and feature gallery are already present locally, but the production checkpoint set and bundled segmentation checkpoints are not staged into the ANIMA layout yet.

## Pretrained Weights
| Model | Size | Source | Path on Server | Status |
|-------|------|--------|---------------|--------|
| SigLIP-2 Base Patch16 384 | base | `google/siglip2-base-patch16-384` | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/siglip2-base-patch16-384/` | MISSING |
| CLIP ViT-B/32 retriever | base | `openai/clip-vit-base-patch32` | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/clip-vit-base-patch32/` | MISSING |
| Stable Diffusion 2.1 feature extractor | base | `sd2-community/stable-diffusion-2-1` | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/sd2-community-stable-diffusion-2-1/` | MISSING |
| SAM ViT-H | ViT-H | `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth` | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/sam_vit_h_4b8939.pth` | MISSING |
| GroundingDINO SwinT OGC | Swin-T | `https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth` | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/groundingdino_swint_ogc.pth` | MISSING |
| DROID masked-image feature gallery | 1.40 MB | bundled local artifact | `repositories/RAAP/datasets/droid_masked_images_features.h5` | DONE |

## Datasets
| Dataset | Size / Count | Split | Source | Path | Status |
|---------|---------------|-------|--------|------|--------|
| DROID masked-image subset | 58 train / 26 test across open-close tasks and pickup tasks | 70/30 per task | bundled with reference repo | `repositories/RAAP/datasets/droid_masked_images/` | DONE |
| HOI4D masked-image subset | 334 train / 145 test across bowl, bottle, mug HOI tasks | 70/30 per task | bundled with reference repo | `repositories/RAAP/datasets/droid_masked_images/` | DONE |
| RAAP similarity JSONs | per-task retrieval priors | train / val | bundled with reference repo | `repositories/RAAP/datasets/droid_masked_images/*/*similarities.json` | DONE |
| RAAP feature gallery H5 | 1.40 MB | retrieval | bundled with reference repo | `repositories/RAAP/datasets/droid_masked_images_features.h5` | DONE |
| Local paper PDF | 2.41 MB | n/a | bundled with module repo | `papers/2603.29419_RAAP.pdf` | DONE |

### Bundled task counts from the reference repo
| Task | Train | Test |
|------|------:|-----:|
| `open_the_drawer` | 17 | 8 |
| `close_the_drawer` | 14 | 6 |
| `open_the_microwave` | 19 | 8 |
| `close_the_microwave` | 7 | 3 |
| `open_the_cabinet` | 7 | 3 |
| `close_the_cabinet` | 4 | 2 |
| `pickup_the_bowl` | 7 | 4 |
| `pickup_the_bottle` | 8 | 4 |
| `pickup_the_mug` | 13 | 6 |
| `pickup_the_cup` | 28 | 12 |
| `pickup_the_lid` | 7 | 4 |
| `pickup_the_banana` | 5 | 3 |
| `pickup_the_bowl_hoi` | 176 | 76 |
| `pickup_the_bottle_hoi` | 54 | 24 |
| `pickup_the_mug_hoi` | 104 | 45 |

## Hyperparameters
| Param | Value | Source |
|-------|-------|--------|
| visual backbone | SigLIP-2 base patch16 384 | paper §IV-A |
| transformer layers | 6 | paper §IV-A |
| retrieval references `K` | 3 best, sweep 0..4 | paper Table I, Fig. 4 |
| image size | 384 | ref config `repositories/RAAP/configs/config.yaml` |
| batch size | 4 | ref config `repositories/RAAP/configs/config.yaml` |
| learning rate | `1e-5` | ref config `repositories/RAAP/configs/config.yaml` |
| weight decay | `1e-5` | ref config `repositories/RAAP/configs/config.yaml` |
| epochs | up to 50 | paper §IV-A and ref config |
| early stop patience | 5 epochs without train-loss improvement in training script; paper text says 5 consecutive epochs | paper §IV-A and `train_transformer.py` |
| within-task candidate cap | 2 | ref config |
| cross-task candidate cap | 5 | ref config |
| sampling repeats per query | 5 | paper §IV-A |
| augmentation | horizontal flip of images and direction vectors | paper §IV-A |

## Expected Metrics
| Benchmark | Metric | Paper Value | Our Target |
|-----------|--------|-------------|-----------|
| Task-aware dynamic affordance prediction | overall MAE | `32.55°` (`RAAP K=3`) | `<= 36.0°` |
| Open microwave | MAE | `37.00°` | `<= 40.0°` |
| Close microwave | MAE | `30.88°` | `<= 34.0°` |
| Open drawer | MAE | `16.23°` | `<= 20.0°` |
| Close drawer | MAE | `48.25°` | `<= 52.0°` |
| Pickup bowl | MAE | `31.45°` | `<= 35.0°` |
| Pickup bottle | MAE | `37.67°` | `<= 41.0°` |
| HOI pickup average | MAE | `26.36°` | `<= 30.0°` |
| Real robot unseen-object | success rate | drawer `85/80%`, bowl `90%`, bottle `75%`, mug `70%` | within `-10 pts` |
| Real robot unseen-category | success rate | open cabinet `80%`, close cabinet `100%`, plate `85%`, watering can `60%` | within `-10 pts` |
| MuJoCo pickup kettle | success rate | `85%` | `>= 75%` |

## Reference Code Anchors
| Component | File |
|-----------|------|
| dataset + retrieval sampling | `repositories/RAAP/raap/dataset.py` |
| patch-level vision encoder | `repositories/RAAP/raap/models/patch_encoder.py` |
| dynamic alignment transformer | `repositories/RAAP/raap/models/transformer_regressor.py` |
| training loop | `repositories/RAAP/train_transformer.py` |
| evaluation loop | `repositories/RAAP/val_transformer.py` |
| inference + segmentation + affordance transfer | `repositories/RAAP/inference.py` |
| SD-based dense correspondence utilities | `repositories/RAAP/vision/featurizer/run_featurizer.py` |

## Hardware / Runtime Notes
- Paper runtime: one DROID task trains in about 85 seconds on a single NVIDIA RTX 4090; inference is about 4 seconds on an RTX 4090.
- Real-robot setup in the paper: Franka Emika Research 3 with Intel RealSense D455 or L515.
- Simulation setup in the paper: UR5e in MuJoCo.
- ANIMA adaptation target: CUDA first for paper-faithful reproduction, then bridge to the local ANIMA stack with optional MLX inference experiments only after parity is established.
