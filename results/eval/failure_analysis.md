# Test Set Failure-Case Analysis

- **Evaluation threshold**: `conf >= 0.25`, `IoU >= 0.5`
- **Total False Positives (test split)**: 176
- **Total False Negatives / Missed GT (test split)**: 280
- **Class confusions**: `{'barrier->cone': 2}` (virtually zero cross-class confusion)

## Observed Root Causes (from `failure_grid.png` & `failures/*.jpg`)
1. **Barrier segmentation ambiguity (IoU < 0.50 split/merge errors)**: In `fail_00` and `fail_01`, the detector localizes interlocking orange/white water-filled barriers cleanly, but predicting one continuous box across multiple individually annotated barrier blocks (or splitting one long GT box) causes simultaneous FP + FN penalties at `IoU >= 0.50`.
2. **Heterogeneous `barrier` appearance**: ROADWork includes both concrete Jersey barriers, orange plastic barricades, and thin metallic crowd-control rails (`fail_03_rw_chicago`), lowering recall on slender metal rails.
3. **Distant / low-resolution work-zone clusters**: Far-range barriers across multi-lane intersections (`fail_04_rw_houston`, `fail_05`) fall below ~15 px height at 640px input and are missed.
4. **Lookalike orange channelizers & masonry walls**: Tall orange tubular markers (`fail_02_rw_san_antonio`) occasionally trigger `cone` FPs, and low brick retaining walls trigger occasional `barrier` FPs.

## Legend for `results/eval/failures/`
- **Green**: True Positive ground truth
- **Yellow (`FN:<class>`)**: Missed ground-truth object
- **Red (`FP:<class>`)**: False positive or class confusion

## Visual Summary
![Failure Grid](failure_grid.png)

## Saved Failure Overlays
- `results/eval/failures/fail_00_rw_columbus_14d98d8b366d418c92c11c2a0fa33911_000003_00150.jpg`
- `results/eval/failures/fail_01_rw_pittsburgh_ba29ad7e6db8487aaa623c38569c163f_000001_14880.jpg`
- `results/eval/failures/fail_02_rw_san_antonio_43beaf3d39a249d5a2e65f0b2c016b7c_000001_05250.jpg`
- `results/eval/failures/fail_03_rw_chicago_69ca1fd5ab5548fc8f0db32ab01a63f8_000001_07230.jpg`
- `results/eval/failures/fail_04_rw_houston_72bd145a61e04b9c8d774dafe2c39f2f_000001_08040.jpg`
- `results/eval/failures/fail_05_rw_washington_dc_377500fa23204e30a75bc64da56ea27c_000000_14310.jpg`
- `results/eval/failures/fail_06_rw_columbus_ac5aa017fffd46a58c2df7ae14c3bd27_000002_12000.jpg`
- `results/eval/failures/fail_07_rw_columbus_b3a57daf3ba7406baeabd4ba18dc2933_000001_03900.jpg`
- `results/eval/failures/fail_08_rw_philadelphia_1b840ba13539483cac9db9f30a6047f6_000002_13590.jpg`
- `results/eval/failures/fail_09_rw_san_francisco_20c4fb2c1950438ca3be0130fc23a6f8_000001_06450.jpg`
- `results/eval/failures/fail_10_rw_washington_dc_04f054ab9f5245ccbdd8fc8d22532dd1_000003_21990.jpg`
- `results/eval/failures/fail_11_rw_charlotte_844901b283d64e69bbcc4fe6ce59449b_000002_14790.jpg`
