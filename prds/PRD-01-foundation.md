# PRD-01: Foundation & Config

> Module: MANIP-RAAP | Priority: P0  
> Depends on: None  
> Status: ⬜ Not started

## Objective

Create a clean ANIMA package foundation for RAAP so the project can load configs, read the bundled DROID / HOI4D subset, and materialize task-aware retrieval memory without relying on the stale BENZAITEN scaffold.

## Context (from paper)

RAAP begins from a structured affordance memory that stores segmented crops, retrieval features, task labels, and 2D affordances, then builds all later prediction stages on top of that memory.

**Paper reference:** §III-A "Affordance Memory", §IV-A "Datasets"  
Key phrase: "construct a visual affordance memory"

## Acceptance Criteria

- [ ] `src/anima_manip_raap/` exists with package metadata, versioning, and config loading
- [ ] `src/anima_manip_raap/data/dataset.py` loads the bundled split JSONs and emits query images, theta vectors, optional contact points, and retrieved references
- [ ] `src/anima_manip_raap/data/memory_index.py` can build task-aware retrieval memory entries with `(crop, feature_key, task, affordance)`
- [ ] Test: `uv run pytest tests/test_config.py tests/test_dataset.py tests/test_memory_index.py -v` passes
- [ ] Config and path defaults point to real local assets under this repo or the shared ANIMA volume

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_manip_raap/__init__.py` | package entry | — | ~20 |
| `src/anima_manip_raap/version.py` | module version | — | ~10 |
| `src/anima_manip_raap/config.py` | Pydantic settings and typed config | §IV-A | ~120 |
| `src/anima_manip_raap/types.py` | task / affordance dataclasses | §III-A | ~80 |
| `src/anima_manip_raap/data/dataset.py` | cleaned split loader | §III-A, §IV-A | ~220 |
| `src/anima_manip_raap/data/memory_index.py` | retrieval memory builder | §III-A | ~180 |
| `tests/test_config.py` | config tests | — | ~60 |
| `tests/test_dataset.py` | dataset contract tests | — | ~120 |
| `tests/test_memory_index.py` | memory-index tests | — | ~100 |
| `configs/raap/default.toml` | ANIMA default config | §IV-A + ref config | ~80 |

## Architecture Detail (from paper)

### Inputs
- `image_path: str`
- `trajectory: list[list[float]]`
- `task: str`
- `similarity_json: dict`

### Outputs
- `AffordanceSample.image: Tensor[3, 384, 384]`
- `AffordanceSample.theta: Tensor[2]`
- `AffordanceSample.task: str`
- `AffordanceSample.references: list[ReferenceSample]`

### Algorithm

```python
# Paper Section III-A — Affordance Memory

@dataclass
class Affordance2D:
    contact_uv: tuple[int, int] | None
    action_xy: tuple[float, float]


@dataclass
class MemoryEntry:
    crop_path: str
    feature_key: str
    task: str
    affordance: Affordance2D


class TaskAwareMemoryIndex:
    def build(self, root: Path) -> list[MemoryEntry]:
        ...
```

## Dependencies

```toml
pydantic = ">=2.7"
pyyaml = ">=6.0"
pillow = ">=10.0"
torch = ">=2.1"
torchvision = ">=0.16"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| DROID / HOI4D masked subset | bundled | `repositories/RAAP/datasets/droid_masked_images/` | DONE |
| Feature gallery | 1.40 MB | `repositories/RAAP/datasets/droid_masked_images_features.h5` | DONE |
| Paper PDF | 2.41 MB | `papers/2603.29419_RAAP.pdf` | DONE |

## Test Plan

```bash
uv run pytest tests/test_config.py tests/test_dataset.py tests/test_memory_index.py -v
uv run ruff check src/ tests/
```

## References

- Paper: §III-A, §IV-A
- Reference impl: `repositories/RAAP/raap/dataset.py`
- Depends on: None
- Feeds into: PRD-02, PRD-03
