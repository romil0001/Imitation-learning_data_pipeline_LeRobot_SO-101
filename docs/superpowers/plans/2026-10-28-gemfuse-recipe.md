# Gemfuse Recipe Implementation Plan

> **For agentic workers:** Implement task-by-task; run the listed tests after each task.

**Goal:** Ship recipe YAML, inference wrappers, `gemfuse` plugin, CLI wiring, and unit tests.

**Tech stack:** Existing SO101 Python package, pytest, optional YAML via PyYAML if already used.

## File map

| File | Role |
|------|------|
| `config/recipes/gemfuse_1p3b_r18.yaml` | Default recipe knobs |
| `so101/recipe.py` | Parse + merge CLI overrides + `apply_inference_recipe` |
| `so101/policy_wrappers.py` | AsyncReplan / LowPass / Freespace |
| `so101/algorithms/plugins/gemfuse.py` | Register + load gemfuse checkpoint |
| `so101/algorithms/registry.py` | Extend `LoadContext`; wrap in `load_policy` |
| `so101/cli.py` / `so101/eval.py` | Flags → eval → LoadContext |
| `tests/test_recipe_wrappers.py` | Unit tests |
| `tests/test_cli.py` / `tests/test_algorithms.py` | Parser + catalog |

## Tasks

### Task 1: Recipe + wrappers + tests
### Task 2: gemfuse plugin + LoadContext/CLI/eval wire
### Task 3: Run pytest for touched tests
