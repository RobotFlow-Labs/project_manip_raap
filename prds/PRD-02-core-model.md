# PRD-02: Core Model

> Module: MANIP-RAAP | Priority: P0  
> Depends on: PRD-01  
> Status: ⬜ Not started

## Objective

Implement the paper-faithful RAAP model core: top-1 static contact transfer with dense SD correspondence plus top-K dynamic direction prediction with SigLIP-2, FiLM, dual-weighted cross-attention, and Transformer fusion.

## Context (from paper)

The paper’s central design is to treat static and dynamic affordance differently: dense correspondence is reliable for contact transfer, while direction prediction needs aggregation across multiple retrieved references.

**Paper reference:** §III-B "Retrieval and Static Affordance Transfer", §III-C "Learning Dynamic Affordance via Retrieval-Augmented Alignment"  
Key phrase: "static and dynamic affordance components separately"

## Acceptance Criteria

- [ ] `src/anima_manip_raap/vision/sd_correspondence.py` transfers a contact point from a top-1 reference image
- [ ] `src/anima_manip_raap/models/siglip_encoder.py` exposes patch tokens of shape `Tensor[B, 576, 512]` for 384px inputs
- [ ] `src/anima_manip_raap/models/alignment_transformer.py` implements FiLM modulation, dual-weighted cross-attention, and CLS-head regression to `Tensor[B, 2]`
- [ ] `scripts/train.py` optimizes normalized direction output using MSE over unit vectors
- [ ] Test: `uv run pytest tests/test_sd_correspondence.py tests/test_alignment_transformer.py tests/test_train_step.py -v` passes
- [ ] Benchmark: the implementation path supports `K=0..4`, with `K=3` as the default paper-faithful mode

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_manip_raap/vision/sd_correspondence.py` | dense contact transfer | §III-B | ~200 |
| `src/anima_manip_raap/models/siglip_encoder.py` | patch-token encoder | §III-C, §IV-A | ~140 |
| `src/anima_manip_raap/models/film.py` | FiLM action conditioning | Eq. 2 | ~80 |
| `src/anima_manip_raap/models/cross_attention.py` | gated cross-attention | Eq. 3-6 | ~160 |
| `src/anima_manip_raap/models/alignment_transformer.py` | full dynamic model | §III-C | ~220 |
| `src/anima_manip_raap/training/losses.py` | normalized MSE / angular utilities | Eq. 7 | ~80 |
| `scripts/train.py` | paper-faithful training loop | §IV-A | ~220 |
| `tests/test_sd_correspondence.py` | static-transfer tests | — | ~90 |
| `tests/test_alignment_transformer.py` | model-shape tests | — | ~120 |
| `tests/test_train_step.py` | one-step optimization test | — | ~100 |

## Architecture Detail (from paper)

### Inputs
- Query patch tokens: `Tensor[B, 576, 512]`
- Retrieved patch tokens: `Tensor[B, K, 576, 512]`
- Retrieved action vectors: `Tensor[B, K, 2]`
- Similarity weights: `Tensor[B, K]`
- Static source contact: `(u, v)` pixel in the top-1 reference image

### Outputs
- Static contact point: `(u_q, v_q)`
- Dynamic direction: `Tensor[B, 2]`

### Algorithm

```python
# Paper Section III-C — Retrieval-Augmented Alignment

class RAAPDynamicHead(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, num_heads: int = 8):
        super().__init__()
        self.query_encoder = SiglipPatchEncoder("google/siglip2-base-patch16-384")
        self.film = FiLMModulation(d_model=hidden_dim, theta_dim=2)
        self.cross_attn = DualWeightedCrossAttention(d_model=hidden_dim, num_heads=num_heads)
        self.encoder = nn.TransformerEncoder(...)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2))

    def forward(self, q_tokens, ref_tokens, ref_theta, sim_scores):
        ref_tokens = self.film(ref_tokens, ref_theta)
        fused = self.cross_attn(q_tokens, ref_tokens, sim_scores)
        cls = self.encoder(fused)[:, 0]
        return F.normalize(self.head(cls), dim=-1)
```

## Dependencies

```toml
transformers = ">=4.45"
diffusers = ">=0.30"
h5py = ">=3.11"
scipy = ">=1.13"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| SigLIP-2 base weights | base | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/siglip2-base-patch16-384/` | `huggingface-cli download google/siglip2-base-patch16-384` |
| Stable Diffusion 2.1 weights | base | `/Volumes/AIFlowDev/RobotFlowLabs/models/vision/sd2-community-stable-diffusion-2-1/` | `huggingface-cli download sd2-community/stable-diffusion-2-1` |
| Similarity JSONs | bundled | `repositories/RAAP/datasets/droid_masked_images/**` | DONE |

## Test Plan

```bash
uv run pytest tests/test_sd_correspondence.py tests/test_alignment_transformer.py tests/test_train_step.py -v
uv run python scripts/train.py --config configs/raap/default.toml --task open_the_drawer
```

## References

- Paper: §III-B, §III-C, Eq. 2-7, §IV-A
- Reference impl: `repositories/RAAP/raap/models/transformer_regressor.py`
- Depends on: PRD-01
- Feeds into: PRD-03, PRD-04
