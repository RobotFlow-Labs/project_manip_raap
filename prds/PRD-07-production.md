# PRD-07: Production

> Module: MANIP-RAAP | Priority: P2  
> Depends on: PRD-04, PRD-05, PRD-06  
> Status: ⬜ Not started

## Objective

Freeze RAAP into a release-quality ANIMA module with exported artifacts, runtime safeguards, reproducibility documentation, and a validation checklist that distinguishes paper parity from ANIMA-specific hardening.

## Context (from paper)

The conclusion positions RAAP as a data-efficient, generalizable manipulation module; production work should preserve that behavior while explicitly handling missing assets, runtime failures, and release packaging.

**Paper reference:** §V "Conclusion"  
Key phrase: "data-efficient and generalizable solution"

## Acceptance Criteria

- [ ] `scripts/export_release.py` packages config, checkpoint, metric report, and model card
- [ ] runtime detects missing checkpoints or segmentation assets and enters a declared degraded mode instead of failing silently
- [ ] validation checklist covers paper parity, API health, ROS2 smoke, and export reproducibility
- [ ] Test: `uv run pytest tests/test_export_release.py tests/test_runtime_guards.py -v` passes
- [ ] Release bundle is restorable on a clean machine with documented commands

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `scripts/export_release.py` | export bundle builder | §V adaptation | ~180 |
| `src/anima_manip_raap/runtime_guards.py` | missing-asset safeguards | §V adaptation | ~100 |
| `artifacts/model_card.md` | reproducibility and intended-use card | §IV/V adaptation | ~120 |
| `tests/test_export_release.py` | export tests | — | ~90 |
| `tests/test_runtime_guards.py` | degraded-mode tests | — | ~90 |

## Architecture Detail (from paper)

### Inputs
- trained checkpoint
- config snapshot
- metric report
- asset manifest

### Outputs
- release directory with model, config, report, and model card
- machine-readable validation summary

### Algorithm

```python
def export_release_bundle(run_dir: Path, out_dir: Path) -> Path:
    copy_checkpoint(run_dir / "checkpoints", out_dir / "model")
    write_model_card(out_dir / "model_card.md")
    write_validation_summary(out_dir / "validation.json")
    return out_dir
```

## Dependencies

```toml
jinja2 = ">=3.1"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| trained checkpoint | per run | `artifacts/checkpoints/` | produced by PRD-02 |
| evaluation report | per run | `artifacts/reports/` | produced by PRD-04 |

## Test Plan

```bash
uv run pytest tests/test_export_release.py tests/test_runtime_guards.py -v
uv run python scripts/export_release.py --run-dir artifacts/runs/latest --out-dir artifacts/releases/raap
```

## References

- Paper: §V
- Depends on: PRD-04, PRD-05, PRD-06
- Feeds into: release / deployment
