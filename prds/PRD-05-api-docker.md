# PRD-05: API & Docker

> Module: MANIP-RAAP | Priority: P1  
> Depends on: PRD-03, PRD-04  
> Status: ⬜ Not started

## Objective

Wrap the reproduced RAAP inference stack in a deterministic API and container interface so other ANIMA modules can request affordance predictions without importing research scripts directly.

## Context (from paper)

The paper itself is not a service design, but its inference graph is compact and deterministic enough to expose as a single prediction endpoint once the reproduction path is validated.

**Paper reference:** Fig. 2, §III-D, §V  
Key phrase: "data-efficient and generalizable solution"

## Acceptance Criteria

- [ ] `src/anima_manip_raap/api/app.py` serves a `/predict` endpoint that returns contact point, direction, and optional 3D execution proposal
- [ ] `docker/Dockerfile` and `docker/docker-compose.yml` are updated for the RAAP runtime and checkpoint mounts
- [ ] API health checks validate model readiness and asset availability
- [ ] Test: `uv run pytest tests/test_api.py -v` passes
- [ ] Smoke: `docker compose up` exposes a working health endpoint

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_manip_raap/api/schemas.py` | request / response models | Fig. 2 adaptation | ~120 |
| `src/anima_manip_raap/api/app.py` | FastAPI service | Fig. 2 adaptation | ~180 |
| `docker/Dockerfile` | RAAP container image | — | ~80 |
| `docker/docker-compose.yml` | local service stack | — | ~60 |
| `tests/test_api.py` | endpoint contract tests | — | ~100 |

## Architecture Detail (from paper)

### Inputs
- request image bytes or path
- task string
- optional depth map
- optional segmentation prompt

### Outputs
- `contact_uv`
- `direction_xy`
- `contact_3d`
- `tau_3d`
- debug metadata: `retrieved_keys`, `k_used`, `checkpoint_name`

### Algorithm

```python
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    result = pipeline.run(req.rgb, req.depth, req.task, req.segment_prompt)
    return PredictResponse.model_validate(result)
```

## Dependencies

```toml
fastapi = ">=0.115"
uvicorn = ">=0.30"
python-multipart = ">=0.0.9"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| exported checkpoint | per model | `/app/artifacts/checkpoints/raap.pt` | produced by PRD-02 |
| segmentation checkpoints | large | mounted into `/app/assets/ckpts/` | see ASSETS.md |

## Test Plan

```bash
uv run pytest tests/test_api.py -v
docker compose up --build
curl http://localhost:8000/health
```

## References

- Paper: Fig. 2, §III-D, §V
- Depends on: PRD-03, PRD-04
- Feeds into: PRD-06, PRD-07
