# BEV Homography and Ground-Plane Consistency Check

Both projections use the same camera assumptions and flat-ground geometry. These differences quantify agreement between implementations. The ROADWork examples use estimated BDD100K intrinsics and are illustrative.

- **Objects compared**: 15
- **Mean |Z_BEV - Z_ground_plane| / Z_ground_plane**: `0.000000%` (mathematically exact homography equivalence)
- **Mean |Z_BEV - Z_fused| / Z_fused**: `2.55%`

| Image | Class | X_BEV (m) | Z_BEV (m) | Z_GroundPlane (m) | Z_Fused (m) | GP Diff (%) | Fused Diff (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -1.06 | 5.78 | 5.78 | 5.97 | 0.0000% | 3.23% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -3.30 | 5.62 | 5.62 | 5.81 | 0.0000% | 3.19% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -1.73 | 3.28 | 3.28 | 3.47 | 0.0000% | 5.53% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -1.43 | 4.67 | 4.67 | 4.90 | 0.0000% | 4.54% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -3.66 | 4.99 | 4.99 | 5.19 | 0.0000% | 3.87% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -0.71 | 6.53 | 6.53 | 6.72 | 0.0000% | 2.92% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -2.77 | 6.51 | 6.51 | 6.70 | 0.0000% | 2.82% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -2.50 | 7.19 | 7.19 | 7.33 | 0.0000% | 1.93% |
| rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg | cone | -2.44 | 7.57 | 7.57 | 7.69 | 0.0000% | 1.65% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000001_06630.jpg | cone | +2.81 | 4.90 | 4.90 | 5.04 | 0.0000% | 2.80% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000003_18300.jpg | cone | +1.93 | 5.22 | 5.22 | 5.29 | 0.0000% | 1.28% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000006_00600.jpg | barrier | -1.86 | 2.61 | 2.61 | 2.61 | 0.0000% | 0.00% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000006_00600.jpg | barrier | -2.84 | 5.05 | 5.05 | 5.17 | 0.0000% | 2.29% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000006_00600.jpg | cone | -3.76 | 4.81 | 4.81 | 4.89 | 0.0000% | 1.66% |
| rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000006_00600.jpg | barrier | +0.76 | 6.93 | 6.93 | 6.96 | 0.0000% | 0.50% |
