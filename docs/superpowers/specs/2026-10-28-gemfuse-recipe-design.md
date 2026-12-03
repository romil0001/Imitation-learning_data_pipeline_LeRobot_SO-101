# Gemfuse recipe inference (design)

Approved option **B**: inference recipe wrappers + `gemfuse` plugin stub.

## Goals

- Named recipe `gemfuse 1p3b r18 post … 45k async replan 25 act5 low pass frespace2x`
- Wrappers work on ACT / SmolVLA / hybrid base
- `gemfuse` loads a user-supplied checkpoint or errors clearly

## Components

1. `config/recipes/gemfuse_1p3b_r18.yaml` + `so101/recipe.py`
2. `so101/policy_wrappers.py` — async replan, low-pass EMA, freepace×N
3. `so101/algorithms/plugins/gemfuse.py` — ML policy registration
4. CLI `--recipe` and overrides; `LoadContext` fields; apply in `load_policy`

## Wrapper order

Innermost chunk policy → async/act5 → freepace → low-pass → (hybrid already outer if `--policy hybrid`).
