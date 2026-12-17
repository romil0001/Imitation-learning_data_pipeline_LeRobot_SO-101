# Snapshot: hybrid ACT + depth fuse (2026-12-03)

Working baseline after live eval on `so101_bag_clip_bowl_trimmed`.

Grasp + lift worked with continuous fuse; place-in-bowl uses pure ACT after HELD.

## Files in this folder

| File | Live path |
|------|-----------|
| `hybrid_grasp.yaml` | `config/hybrid_grasp.yaml` |
| `depth_grasp.py` | `so101/depth_grasp.py` |

## Behavior

1. **Warmup** (~15 frames) — hold still while ACT starts  
2. **Fuse** — blend ACT/depth *deltas* (not absolute poses), rate-limit + EMA  
3. **Vertical** — pure ACT when `|depth−target| < fuse_vert_min_err_mm` (avoids stalling ~5 cm short)  
4. **Lateral** — depth boosts pan when blob is off-center  
5. **Empty pinch** — if jaws bottom out with no stall → open, retreat (`reopen_retreat_deg` × `reopen_frames`), retry up to `retry_on_miss`  
6. **HELD** — stall residual ≥ `stall_gap` after jaws were open → **PLACE mode**  
7. **PLACE** — pure ACT to bowl; keep shut until ACT cmd ≥ `place_release_min`, then release  

## Restore

```bash
cp docs/snapshots/2026-12-03-hybrid-fuse/hybrid_grasp.yaml config/hybrid_grasp.yaml
cp docs/snapshots/2026-12-03-hybrid-fuse/depth_grasp.py so101/depth_grasp.py
```

## Eval command used

```bash
YES=1 INTERACTIVE=0 \
  DATASET_NAME=so101_bag_clip_bowl_trimmed \
  POLICY=hybrid POLICY_BASE=act \
  POLICY_PATH="$PWD/outputs/train/act_so101_bag_clip_bowl_trimmed" \
  GRASP_CONFIG="$PWD/config/hybrid_grasp.yaml" \
  CONTROL_MODE=act25 \
  bash scripts/11_eval_act.sh
```

## Key YAML knobs

- `fuse_mode: true`
- `fuse_act_weight: 0.65`
- `fuse_vert_min_err_mm: 25`
- `max_step_deg: 6` / `place_max_step_deg: 8`
- `detect_grasp: true`, `stall_gap: 4`, `open_seen_min: 40`
- `place_release_min: 45`
