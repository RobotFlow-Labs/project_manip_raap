# MANIP-RAAP — Pipeline Map

## Paper Pipeline → PRD Mapping

| Paper Component | Paper Section | Our File | PRD |
|----------------|---------------|----------|-----|
| Task-aware affordance memory with `(Ig, f, T, A2D)` entries | §III-A | `src/anima_manip_raap/data/memory_index.py` | PRD-01 |
| DROID / HOI4D cleaned split loader and similarity sampling | §III-A, §IV-A | `src/anima_manip_raap/data/dataset.py` | PRD-01 |
| Grounded-SAM object segmentation | §III-A | `src/anima_manip_raap/vision/segmentation.py` | PRD-02 |
| CLIP task-constrained retrieval | §III-B | `src/anima_manip_raap/retrieval/clip_retriever.py` | PRD-03 |
| Stable Diffusion dense correspondence for contact transfer | §III-B | `src/anima_manip_raap/vision/sd_correspondence.py` | PRD-02 |
| SigLIP-2 patch token encoder | §III-C, §IV-A | `src/anima_manip_raap/models/siglip_encoder.py` | PRD-02 |
| FiLM modulation of reference tokens by action vector | Eq. 2, §III-C | `src/anima_manip_raap/models/film.py` | PRD-02 |
| Dual-weighted gated cross-attention and Transformer fusion | Eq. 3-6, §III-C | `src/anima_manip_raap/models/alignment_transformer.py` | PRD-02 |
| Direction-regression training loop with normalized MSE | Eq. 7, §III-C | `scripts/train.py` | PRD-02 |
| Inference graph: segmentation → retrieval → static transfer → dynamic prediction | Fig. 2, §III-B/C | `src/anima_manip_raap/pipelines/inference.py` | PRD-03 |
| 2D affordance lifting to 3D contact, grasp, IK, displacement | §III-D | `src/anima_manip_raap/execution/lift_and_execute.py` | PRD-03 |
| Task-aware MAE evaluation, ablations, K sweep | §IV-A, Table I, Table II, Fig. 4 | `scripts/evaluate.py` | PRD-04 |
| Real-world and MuJoCo validation harness | §IV-B | `scripts/run_realworld_eval.py` / `scripts/run_sim_eval.py` | PRD-04 |
| Service wrapper for ANIMA stack composition | adaptation beyond paper | `src/anima_manip_raap/api/app.py` | PRD-05 |
| ROS2 affordance node and launch entrypoint | adaptation from §III-D, §IV-B | `src/anima_manip_raap/ros2/node.py` | PRD-06 |
| Production export, packaging, release validation | adaptation from §V | `scripts/export_release.py` | PRD-07 |

## Data Flow

`RGB-D frame + task label`
→ `Grounded-SAM segmentation`
→ `CLIP task-filtered retrieval over affordance memory`
→ `Top-1 SD dense correspondence for contact point`
→ `Top-K SigLIP reference encoding`
→ `FiLM-conditioned cross-image alignment`
→ `2D action direction`
→ `3D lift + grasp proposal + IK`
→ `robot execution / API / ROS2 publication`

## Tensor and Geometry Contracts

| Stage | Shape / Type |
|-------|--------------|
| query RGB | `Tensor[B, 3, 384, 384]` |
| query patch tokens | `Tensor[B, 576, 512]` for SigLIP-2 patch16 at 384px |
| retrieved tokens | `Tensor[B, K, 576, 512]` |
| retrieved action vectors | `Tensor[B, K, 2]` as unit direction `[cos(theta), sin(theta)]` |
| static contact point | pixel tuple `(u, v)` or normalized `Tensor[B, 2]` |
| fused CLS output | `Tensor[B, 256]` after Transformer encoder |
| dynamic direction output | `Tensor[B, 2]`, L2-normalized at eval/inference |
| lifted contact | `Tensor[N_pts, 3]` point cloud + chosen `Tensor[3]` surface point |
| motion displacement | `Tensor[3]` local 3D displacement vector |

## ANIMA Implementation Notes

- Build the paper-faithful path first under `src/anima_manip_raap/` and keep the current `src/anima_benzaiten/` scaffold untouched until the implementation pass explicitly migrates metadata.
- Preserve a strict split between paper-faithful reproduction and ANIMA runtime adapters.
- Treat the reference repo as behavioral ground truth for tensor layout, episode sampling, and checkpoint naming, but not as the final package structure.
