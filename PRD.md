# MANIP-RAAP — RAAP Implementation PRD
## ANIMA Wave-7 Manipulation Module

**Status:** PRD suite generated  
**Version:** 0.2  
**Date:** 2026-04-03  
**Paper:** RAAP: Retrieval-Augmented Affordance Prediction with Cross-Image Action Alignment  
**Paper Link:** https://arxiv.org/abs/2603.29419  
**Reference Repo:** https://github.com/waterEand/RAAP  
**Functional Name:** `anima-manip-raap`  
**Domain:** manipulation / task-aware affordance prediction  
**Primary Compute:** CUDA reproduction first, ANIMA integration second

## Build Plan — Executable PRDs

> Total PRDs: 7 | Tasks: 21 | Status: 0/21 complete

| # | PRD | Title | Priority | Tasks | Status |
|---|-----|-------|----------|-------|--------|
| 1 | [PRD-01](prds/PRD-01-foundation.md) | Foundation & Config | P0 | 3 | ⬜ |
| 2 | [PRD-02](prds/PRD-02-core-model.md) | Core Model | P0 | 3 | ⬜ |
| 3 | [PRD-03](prds/PRD-03-inference.md) | Inference Pipeline | P0 | 3 | ⬜ |
| 4 | [PRD-04](prds/PRD-04-evaluation.md) | Evaluation | P1 | 3 | ⬜ |
| 5 | [PRD-05](prds/PRD-05-api-docker.md) | API & Docker | P1 | 3 | ⬜ |
| 6 | [PRD-06](prds/PRD-06-ros2.md) | ROS2 Integration | P1 | 3 | ⬜ |
| 7 | [PRD-07](prds/PRD-07-production.md) | Production | P2 | 3 | ⬜ |

## 1. Executive Summary

RAAP is a paper-faithful affordance-prediction module that decomposes manipulation into two outputs: a static contact point and a dynamic post-contact action direction. The paper’s main contribution is not just retrieval, but a split inference design: top-1 dense feature correspondence transfers the contact point, while a multi-reference alignment transformer predicts direction from several retrieved exemplars using FiLM conditioning and dual-weighted cross-attention.

For ANIMA, the correct build order is:
1. reproduce the paper path on the bundled DROID / HOI4D subsets;
2. match the paper’s task-aware MAE and success-rate trends;
3. then wrap the reproduced model with API, ROS2, and deployment adapters.

## 2. Paper Verification Status

- [x] ArXiv ID verified
- [x] GitHub repo inspected locally at `repositories/RAAP/`
- [x] Paper PDF read locally at `papers/2603.29419_RAAP.pdf`
- [x] Reference dataset subset present locally
- [x] Reference training / validation / inference entrypoints inspected
- [ ] Reference repo executed end-to-end in this module environment
- [ ] Paper metrics rechecked against an ANIMA implementation
- [ ] Real-world / MuJoCo replication verified locally
- **Verdict:** buildable, with no structural red flags

## 3. What We Take From The Paper

- The paper’s task decomposition exactly: `A2D = (c2D, a2D)`, where `c2D` is the contact point and `a2D` is a unit direction vector.
- The retrieval-memory formulation from §III-A, including task labels, segmented object crops, and stored affordance annotations.
- CLIP-based task-constrained retrieval followed by top-K visual retrieval.
- Stable-Diffusion-based dense correspondence for static contact transfer from the top-1 reference.
- SigLIP-2 patch-token encoding, FiLM action conditioning, gated cross-attention, and Transformer fusion for dynamic direction prediction.
- The paper evaluation targets: task-aware MAE on DROID / HOI4D plus real-world and MuJoCo success-rate checks.

## 4. What We Skip

- We do not vendor the entire reference repo into `src/anima_manip_raap`; only the behaviorally necessary pieces will be reimplemented.
- We do not treat the BENZAITEN scaffold naming as canonical. The implementation target is `anima_manip_raap`.
- We do not claim MLX parity in the reproduction phase. CUDA-faithful reproduction comes first.
- We do not expand into long-horizon or multi-object planning during the initial PRD suite; the paper itself flags that as future work.

## 5. What We Adapt

- Paper execution uses Franka + RealSense / UR5e + MuJoCo; ANIMA needs service and ROS2 wrappers around the same affordance core.
- The paper is open-loop at execution time. The ANIMA production plan adds health checks, degraded modes, and runtime contracts without changing the learned affordance core.
- The reference repo mixes demo code, third-party segmentation code, and research scripts. ANIMA will split these into `data/`, `models/`, `pipelines/`, `execution/`, `api/`, and `ros2/`.

## 6. Architecture

### Inputs
- Query RGB image: `Tensor[B, 3, 384, 384]`
- Optional depth or point cloud for lifting: `Tensor[B, H, W]` or `Tensor[B, N_pts, 3]`
- Task label: string such as `open_the_drawer`
- Retrieved reference set: top-K task-relevant affordance exemplars

### Outputs
- Static contact point: `(u, v)` in image coordinates
- Dynamic action direction: `Tensor[B, 2]`, L2-normalized
- Optional execution plan: `contact_3d`, `grasp_pose`, `tau_3d`

### Core blocks
1. `Grounded-SAM` segments the object crop used for memory lookup.
2. `CLIP` filters by task and retrieves top-K relevant entries.
3. `Stable Diffusion` dense correspondence transfers `c2D` from the top-1 reference.
4. `SigLIP-2` encodes query and reference patch tokens.
5. `FiLM` injects each reference action vector into its token stream.
6. `Cross-attention + Transformer` fuses query tokens with weighted reference tokens.
7. `MLP head` predicts `a2D`.
8. `3D lift + grasp sampling + IK` turns 2D affordance into execution.

## 7. Implementation Phases

### Phase 1 — Paper-faithful Reproduction
- [ ] Replace BENZAITEN metadata with `MANIP-RAAP` metadata in implementation paths
- [ ] Rebuild the dataset, retrieval, static transfer, and dynamic model in `src/anima_manip_raap/`
- [ ] Reproduce Table I / Table II trends on the bundled subsets

### Phase 2 — Inference and Execution
- [ ] Rebuild the full inference graph from Fig. 2
- [ ] Implement 2D-to-3D lifting and execution contracts from §III-D
- [ ] Provide visual debugging artifacts for contact and direction outputs

### Phase 3 — ANIMA Service Integration
- [ ] Add FastAPI service and Docker packaging
- [ ] Add ROS2 node and launch path
- [ ] Expose deterministic config / checkpoint loading contracts

### Phase 4 — Production Hardening
- [ ] Add export, packaging, validation, and degraded modes
- [ ] Freeze release artifacts and a reproducibility report
- [ ] Prepare release-ready documentation

## 8. Datasets

| Dataset | Size | URL / Source | Phase Needed |
|---------|------|--------------|-------------|
| DROID masked-image subset | about 18 samples per task on average | bundled at `repositories/RAAP/datasets/droid_masked_images/` | Phase 1 |
| HOI4D masked-image subset | about 160 samples per task on average | bundled at `repositories/RAAP/datasets/droid_masked_images/` | Phase 1 |
| Similarity JSONs | per-task retrieval priors | bundled local JSONs | Phase 1 |
| Feature gallery H5 | 1.40 MB | bundled local H5 | Phase 1 / 2 |

## 9. Dependencies on Other Wave Projects

| Needs output from | What it provides |
|------------------|------------------|
| None required for reproduction | n/a |
| Optional future execution bridge | shared manip execution utilities if ANIMA standardizes grasp / IK wrappers |

## 10. Success Criteria

- Dynamic-affordance reproduction achieves overall MAE at or better than `36°` on the bundled subset, with the paper target of `32.55°`.
- `K=3` beats `K=0` and materially beats single-reference behavior on open / close tasks.
- Real-world / simulator adapter path is able to express the paper’s execution tuple `(contact_3d, grasp_pose, tau_3d)` even before hardware hookup.
- Service wrappers do not change the inference numerics relative to the offline pipeline.

## 11. Risk Assessment

- The paper omits some implementation details that the reference code fills in, so reproduction accuracy depends on careful extraction from the repo.
- Static contact transfer depends on third-party feature-extraction code around Stable Diffusion; that path is brittle and should be isolated early.
- Real robot success rates depend on execution mechanics, not only 2D affordance accuracy; paper-faithful perception alone will not guarantee hardware parity.
- The current project scaffold still contains stale BENZAITEN naming; implementation tasks must normalize that before coding expands.

## 12. Execution Files

- [ASSETS](ASSETS.md)
- [Pipeline Map](PIPELINE_MAP.md)
- [PRD Suite](prds/README.md)
- [Task Index](tasks/INDEX.md)

## 13. Demo Readiness

- Minimum credible demo: offline inference on the bundled subset with qualitative contact + direction overlays and a paper-metric comparison report.
- Stronger demo: MuJoCo or ROS2-wrapped inference path that emits 3D execution proposals from RGB-D inputs.
