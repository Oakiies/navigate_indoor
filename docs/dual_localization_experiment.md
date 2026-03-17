# Dual Localization Experiment

This project now supports a visual ORB vs SuperPoint/SuperGlue comparison in debug mode.

## Goal

Keep ORB as the navigation baseline, run SuperPoint/SuperGlue on the same incoming frame in debug mode, and compare the two pipelines by eye before switching the production path.

## Current Comparison Setup

- Retrieval stays the same (`NetVLAD` when available).
- Navigation output still follows the baseline ORB result.
- In debug mode, each frame stores two localization records:
  - `orb`: baseline pipeline used for navigation
  - `superpoint`: comparison pipeline using `keyframes_superpoint`

## Fair Test Protocol

1. Use the same uploaded video for both modes.
2. Keep `frame interval`, destination, and active floor identical.
3. Enable debug mode before starting navigation.
4. Open the debug modal and switch between `ORB` and `SuperPoint` in the compare menu.
5. Compare these fields visually:
   - localized map position
   - heading/orientation
   - number of matches
   - number of inliers
   - per-frame localization time

## Metrics To Track

Use the structure in `config/debug_comparison_metrics_schema.json` as the reference log format.

Recommended summary metrics:

- success rate per mode
- median and p95 localization time per mode
- average inliers per successful frame
- average matches per successful frame
- number of obvious false localizations (manual inspection)
- heading jumps or unstable pose frames (manual inspection)

## Build Step For SuperPoint Database

```powershell
py -3 build_superpoint_database.py
```

Optional examples:

```powershell
py -3 build_superpoint_database.py --floor floor5
py -3 build_superpoint_database.py --max-distance 4.0 --force
```

## Notes

- The SuperPoint database reuses the existing ORB keyframe images and inherits map-point ids from the nearest ORB keypoints.
- This is suitable for comparison and prototyping.
- For the cleanest final benchmark, a native SuperPoint/SuperGlue map rebuild is still better than re-indexing an ORB map.
