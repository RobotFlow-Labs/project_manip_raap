# PRD-04: Evaluation

> Module: MANIP-RAAP | Priority: P1  
> Depends on: PRD-02, PRD-03  
> Status: ⬜ Not started

## Objective

Reproduce the paper’s measurement story: task-aware MAE on the bundled DROID / HOI4D subset, dual-weighting ablations, K sweeps, and a structured comparison against paper numbers.

## Context (from paper)

The paper’s main quantitative claim is that `RAAP K=3` materially improves directional MAE over RAM, A0, and the no-retrieval ablation, especially on open / close tasks.

**Paper reference:** §IV-A, Table I, Table II, Fig. 4  
Key phrase: "retrieval-augmented alignment substantially enhances"

## Acceptance Criteria

- [ ] `scripts/build_splits.py` reproduces the paper-style cleaned 70/30 split logic from the bundled data
- [ ] `scripts/evaluate.py` reports Mean Angular Error in degrees and supports K sweeps and ablation modes
- [ ] `scripts/report_metrics.py` emits a markdown report that compares ANIMA results with Table I / Table II / Fig. 4
- [ ] Test: `uv run pytest tests/test_eval_metrics.py tests/test_split_builder.py -v` passes
- [ ] Benchmark: report includes paper targets for overall MAE `32.55°` and K sweep best around `K=3`

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `scripts/build_splits.py` | cleaned split generation | §IV-A | ~160 |
| `scripts/evaluate.py` | offline metric runner | Eq. 8, Table I/II | ~220 |
| `scripts/report_metrics.py` | paper-comparison report | §IV-A/B | ~140 |
| `tests/test_eval_metrics.py` | MAE metric tests | Eq. 8 | ~80 |
| `tests/test_split_builder.py` | leakage and split tests | §IV-A | ~90 |

## Architecture Detail (from paper)

### Inputs
- Predicted direction: `Tensor[B, 2]`
- Ground-truth direction: `Tensor[B, 2]`
- Task metadata and split manifests

### Outputs
- `mae_deg: float`
- per-task table rows
- ablation summary over `{full, sim_only, gating_only, uniform}`

### Algorithm

```python
# Paper Equation 8 — Mean Angular Error

def mean_angular_error(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> torch.Tensor:
    pred_u = F.normalize(pred_xy, dim=-1)
    gt_u = F.normalize(gt_xy, dim=-1)
    dots = (pred_u * gt_u).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dots)).mean()
```

## Dependencies

```toml
pandas = ">=2.2"
matplotlib = ">=3.9"
seaborn = ">=0.13"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| Bundled split JSONs | small JSONs | `repositories/RAAP/datasets/droid_masked_images/*/train_test_split.json` | DONE |
| Checkpoints | per run | `artifacts/checkpoints/` | produced by PRD-02 |

## Test Plan

```bash
uv run pytest tests/test_eval_metrics.py tests/test_split_builder.py -v
uv run python scripts/evaluate.py --config configs/raap/default.toml --task open_the_drawer --k 3
```

## References

- Paper: §IV-A, Eq. 8, Table I, Table II, Fig. 4
- Reference impl: `repositories/RAAP/val_transformer.py`
- Depends on: PRD-02, PRD-03
- Feeds into: PRD-05, PRD-07
