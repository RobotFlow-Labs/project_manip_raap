# MANIP-RAAP Task Index

## Build Order

### PRD-01 Foundation & Config
1. [PRD-0101](PRD-0101.md) — Normalize package metadata and config roots
2. [PRD-0102](PRD-0102.md) — Implement typed configs and affordance sample contracts
3. [PRD-0103](PRD-0103.md) — Build dataset loader and task-aware memory index

### PRD-02 Core Model
4. [PRD-0201](PRD-0201.md) — Implement SD-based static contact transfer
5. [PRD-0202](PRD-0202.md) — Implement SigLIP FiLM cross-attention dynamic head
6. [PRD-0203](PRD-0203.md) — Build paper-faithful training loop

### PRD-03 Inference Pipeline
7. [PRD-0301](PRD-0301.md) — Build CLIP retrieval and segmentation wrappers
8. [PRD-0302](PRD-0302.md) — Implement inference pipeline and 2D-to-3D lifting
9. [PRD-0303](PRD-0303.md) — Add CLI and qualitative visualization outputs

### PRD-04 Evaluation
10. [PRD-0401](PRD-0401.md) — Rebuild cleaned split generation
11. [PRD-0402](PRD-0402.md) — Add MAE, ablations, and K-sweep evaluation
12. [PRD-0403](PRD-0403.md) — Generate paper-comparison reports

### PRD-05 API & Docker
13. [PRD-0501](PRD-0501.md) — Build FastAPI schemas and predict endpoint
14. [PRD-0502](PRD-0502.md) — Package Docker runtime and mounted assets
15. [PRD-0503](PRD-0503.md) — Add API contract and health-check tests

### PRD-06 ROS2 Integration
16. [PRD-0601](PRD-0601.md) — Implement ROS2 message adapters and node
17. [PRD-0602](PRD-0602.md) — Add launch file and config bridge
18. [PRD-0603](PRD-0603.md) — Add ROS2 smoke tests with mocked image flow

### PRD-07 Production
19. [PRD-0701](PRD-0701.md) — Export release bundle and model card
20. [PRD-0702](PRD-0702.md) — Add runtime guards and degraded modes
21. [PRD-0703](PRD-0703.md) — Final validation and reproducibility checklist

## Dependency Rules

- Do not start `PRD-02` until `PRD-01` is complete.
- Do not start `PRD-03` until `PRD-02` has a checkpoint-producing training loop.
- `PRD-04` can begin once `PRD-02` produces predictions and `PRD-03` can run inference.
- Service and ROS2 tasks depend on stable offline inference outputs.
- Production tasks are last.
