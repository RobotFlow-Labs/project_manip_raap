# PRD-03: Inference Pipeline

> Module: MANIP-RAAP | Priority: P0  
> Depends on: PRD-01, PRD-02  
> Status: ⬜ Not started

## Objective

Rebuild the full RAAP inference graph from Fig. 2 so a single RGB-D input and task label can produce a contact point, a direction vector, and a 3D execution proposal.

## Context (from paper)

The paper pipeline retrieves task-relevant references, transfers the contact point by dense correspondence, predicts the action direction through cross-image alignment, then lifts the 2D affordance into a 3D action.

**Paper reference:** Fig. 2, §III-B, §III-D  
Key phrase: "lifts it to 3D for execution"

## Acceptance Criteria

- [ ] `src/anima_manip_raap/pipelines/inference.py` executes segmentation, retrieval, contact transfer, dynamic direction prediction, and visualization
- [ ] `src/anima_manip_raap/execution/lift_and_execute.py` turns `(c2D, a2D)` into `(contact_3d, grasp_pose, tau_3d)`
- [ ] `scripts/infer.py` supports single-image inference with explicit `--image`, `--task`, `--segment-object`, and checkpoint arguments
- [ ] Test: `uv run pytest tests/test_inference_pipeline.py tests/test_lift_and_execute.py -v` passes
- [ ] Benchmark: inference path preserves `K=3` paper mode and a `K=0` no-retrieval ablation

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_manip_raap/retrieval/clip_retriever.py` | task-constrained CLIP retrieval | §III-B | ~160 |
| `src/anima_manip_raap/vision/segmentation.py` | Grounded-SAM wrapper | §III-A | ~120 |
| `src/anima_manip_raap/pipelines/inference.py` | end-to-end inference orchestration | Fig. 2 | ~240 |
| `src/anima_manip_raap/execution/lift_and_execute.py` | 2D-to-3D lift and execution proposal | §III-D | ~180 |
| `scripts/infer.py` | CLI entrypoint | §III-B/D | ~140 |
| `tests/test_inference_pipeline.py` | inference contract tests | — | ~120 |
| `tests/test_lift_and_execute.py` | geometry / execution tests | — | ~100 |

## Architecture Detail (from paper)

### Inputs
- `rgb: Tensor[1, 3, 384, 384]`
- `depth: Tensor[1, H, W] | None`
- `task: str`
- `segment_prompt: str`

### Outputs
- `contact_uv: tuple[int, int]`
- `direction_xy: Tensor[1, 2]`
- `contact_3d: Tensor[3]`
- `tau_3d: Tensor[3]`
- `grasp_pose: Tensor[4, 4]`

### Algorithm

```python
# Paper Figure 2 + Section III-D

class RAAPInferencePipeline:
    def run(self, rgb, depth, task, segment_prompt):
        crop = self.segmenter.crop(rgb, segment_prompt)
        refs = self.retriever.topk(crop, task, k=self.cfg.model.k_retrieval)
        contact_uv = self.static_transfer.transfer(refs[0], crop)
        direction_xy = self.dynamic_model.predict(crop, refs)
        return self.executor.lift(contact_uv, direction_xy, depth)
```

## Dependencies

```toml
fastapi = ">=0.115"
open3d = ">=0.18"
opencv-python = ">=4.10"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| SAM checkpoint | 2.4 GB class | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/sam_vit_h_4b8939.pth` | `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth` |
| GroundingDINO checkpoint | ~700 MB class | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/groundingdino_swint_ogc.pth` | `wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth` |
| Reference images / trajectories | bundled | `repositories/RAAP/datasets/droid_masked_images/` | DONE |

## Test Plan

```bash
uv run pytest tests/test_inference_pipeline.py tests/test_lift_and_execute.py -v
uv run python scripts/infer.py --image repositories/RAAP/demo/drawer.jpg --task open_the_drawer --segment-object drawer
```

## References

- Paper: Fig. 2, §III-B, §III-D
- Reference impl: `repositories/RAAP/inference.py`
- Depends on: PRD-01, PRD-02
- Feeds into: PRD-04, PRD-05, PRD-06
