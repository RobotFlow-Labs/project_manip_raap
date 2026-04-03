# MANIP-RAAP

## Paper
**RAAP: Affordance Prediction (ICRA 2026)**
arXiv: https://arxiv.org/abs/2603.29419

## Module Identity
- Codename: MANIP-RAAP
- Domain: Manipulation
- Part of ANIMA Intelligence Compiler Suite

## Structure
```
project_manip_raap/
├── pyproject.toml
├── configs/
├── src/anima_manip_raap/
├── tests/
├── scripts/
├── papers/          # Paper PDF
├── AGENTS.md        # This file
├── NEXT_STEPS.md
├── ASSETS.md
└── PRD.md
```

## Commands
```bash
uv sync
uv run pytest
uv run ruff check src/ tests/
uv run ruff format src/ tests/
```

## Conventions
- Package manager: uv (never pip)
- Build backend: hatchling
- Python: >=3.10
- Config: TOML + Pydantic BaseSettings
- Lint: ruff
- Git commit prefix: [MANIP-RAAP]
