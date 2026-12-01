# AGENTS.md
## Project
Robotics perception assignment: detect cone, barrier, stop_sign; estimate distance from a monocular camera using geometry; optimize for edge devices; record FPS on CPU and GPU. Deadline: 2026-12-01. Submission = commits to the assignment GitHub repo.
## State (already done, commit 195d9d7)
- YOLO11n fine-tuned. Val mAP50 0.602 / mAP50-95 0.390. Test (used once) mAP50 0.633 / mAP50-95 0.422. Per-class test AP50: cone 0.63, barrier 0.34, stop_sign 0.92.
- Dataset: ROADWork (cones/barriers) + COCO stop sign + BDD100K negatives. BDD100K has no cone/barrier/stop classes (audit in results/label_check/). Split 2440/305/305, sequence-grouped.
- Distance: pinhole + ground-plane fusion, intrinsics f=763px (BDD100K camera) in configs/distance.yaml. No ground-truth depth exists.
- CPU benchmarks (i7-10750H): OpenVINO FP32 29.5 FPS with no mAP loss is the best result. INT8 and pruning lost >2 mAP.
- Extra credit done: BEV homography, ByteTrack + LK optical flow, epipolar derivation.
- STATUS.md is the running log. README.md is the deliverable.
## Environment
- Local laptop: Windows, GTX 1650 Ti blocked by Smart App Control. Do NOT use the local GPU.
- GPU work runs on Google Colab via the connected runtime (A100 / L4 / T4). Dataset is on Google Drive at /content/drive/MyDrive/eric_robotics/dataset_yolo.zip. Public submission remote: https://github.com/platynom/robotics-nav-perception.git
## Rules
- Never fabricate numbers. Anything unmeasured is UNAVAILABLE plus the reason.
- The test set is evaluated ONCE per final model. Select models on val only.
- Config-driven, no hardcoded paths, keep the modules in src/{data,models,distance,optimize,viz}.
- Commit after each task. Update STATUS.md after each task. ruff + pytest must pass before every commit.
- On a failure: 2 fix attempts, then log it and move on. Stop only for credentials or a decision that needs the owner.
- Do not commit datasets, run folders, or files over 50 MB. Save weights to Drive and record their paths.
