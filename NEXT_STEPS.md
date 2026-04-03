# MANIP-RAAP — Execution Ledger

Resume rule: Read this file completely before making changes.
This project covers exactly one paper: RAAP: Retrieval-Augmented Affordance Prediction with Cross-Image Action Alignment.

## 1. Working Rules
- Work only inside `project_manip_raap/`
- Use `uv` for environment and package management
- Target Python `3.11`
- Keep the local Mac path runnable without external checkpoint downloads
- Preserve a clean handoff path for later CUDA/server training

## 2. Paper
- Title: `RAAP: Retrieval-Augmented Affordance Prediction with Cross-Image Action Alignment`
- ArXiv: `2603.29419`
- Repo reference: `repositories/RAAP`
- Local paper PDF: `papers/2603.29419.pdf`
- Verification status: paper-aligned defaults loaded | bundled subset verified | reference repo inspected

## 3. Current Status
- Date: `2026-04-03`
- Phase: `PRD-03 complete locally`
- MVP Readiness: `34%`
- Current active task: `PRD-0401 — rebuild cleaned split generation`

## 4. Completed In This Session
- PRD-01 foundation completed:
  - normalized package from `anima_benzaiten` to `anima_manip_raap`
  - upgraded project baseline to Python `3.11`
  - added typed TOML-backed settings and affordance sample contracts
  - rebuilt dataset + task-aware memory index over bundled RAAP subset
- PRD-02 core local model path completed:
  - implemented `SDContactTransfer`
  - implemented `FiLMModulation`, `SiglipPatchEncoder`, and `RAAPAlignmentModel`
  - implemented normalized-vector loss and deterministic one-step train CLI
- PRD-03 inference path completed:
  - added CLIP-style lightweight retriever
  - added deterministic segmentation wrapper
  - added 2D-to-3D lift + inference pipeline
  - added `scripts/infer.py` and overlay rendering

## 5. Verification Snapshot
- `uv sync --python 3.11 --extra dev` ✅
- `uv run python -c "import anima_manip_raap; print(anima_manip_raap.__version__)"` ✅
- `uv run pytest tests/test_config.py tests/test_dataset.py tests/test_memory_index.py -v` ✅
- `uv run pytest tests/test_sd_correspondence.py tests/test_alignment_transformer.py tests/test_train_step.py -v` ✅
- `uv run python scripts/train.py --config configs/raap/default.toml --task open_the_drawer --max-steps 1` ✅
- `uv run pytest tests/test_inference_pipeline.py tests/test_lift_and_execute.py -v` ✅
- `uv run python scripts/infer.py --image repositories/RAAP/demo/drawer.jpg --task open_the_drawer --segment-object drawer` ✅

## 6. Generated Local Artifacts
- One-step checkpoint: `artifacts/checkpoints/open_the_drawer_k3.pt`
- Inference overlay: `artifacts/inference/overlay.png`

## 7. CUDA / Server Hand-Off Notes
- Local Mac prebuild uses standard `torch` wheels and lightweight fallbacks for encoder/retrieval/segmentation.
- For the CUDA training environment, keep Python `3.11` and use `uv`.
- Expected server bootstrap:
  - `uv sync --python 3.11 --extra dev --extra training`
  - `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu124 torch torchvision`
- The config already records the intended CUDA PyTorch index URL in:
  - `configs/default.toml`
  - `configs/raap/default.toml`

## 8. Next Build Targets
1. PRD-0401: rebuild cleaned split generation from the bundled subset and reference split metadata.
2. PRD-0402: add MAE/K-sweep/ablation evaluation over the current pipeline.
3. PRD-0403: generate paper-comparison outputs and reproducibility summaries.
4. PRD-05+: add API, Docker, and ROS2 after offline evaluation is stable.

## 9. Known Gaps
- SigLIP encoder currently uses a local patch-projector fallback by default; pretrained HF loading is wired but not exercised here.
- Segmentation and retrieval wrappers are deterministic local substitutes, not the final Grounded-SAM / CLIP production backends.
- The train CLI is verified for one-step local execution; long-run GPU training is still pending.

## 10. Session Log
| Date | Agent | What Happened |
|------|-------|---------------|
| 2026-04-03 | Codex | Completed PRD-01 through PRD-03 with local verification, one-step train checkpoint, and inference CLI overlay output |
