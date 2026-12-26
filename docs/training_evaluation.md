# Evaluation v3
Validation uses native image dimensions, crops letterbox padding, interpolates class logits bilinearly, then takes argmax, matching GUI prediction. Loss is still calculated at network resolution; Dice and background diagnostics use native masks.

A single displayed mean Dice balances source domains equally, so old CardiacUDC frames cannot hide poor predictions on user video frames. Per-source Dice is stored internally in checkpoint metrics and history.jsonl for selection and audit, but not printed separately.

Selection score = balanced mean Dice - 0.1 * background false-positive pixel fraction. Eligibility requires every source Dice >= starting source Dice - 0.01 and background pixel fraction <= starting fraction + 0.002. Frame FP rate is diagnostic only; a frame counts as positive when at least 0.1% of native pixels are foreground. A lone pixel cannot dominate checkpoint selection. Baseline reference persists through resume. Old evaluation versions require --checkpoint, not --resume.

Frozen accepted_v7: 100 training (59 CardiacUDC, 14 user video, 27 background), 21 segmentation validation (14 CardiacUDC, 7 video from 4 whole source videos), 9 background validation. Previous CardiacUDC holdout retained to avoid moving previously trained patients into validation. Exact pixel IDs and source groups disjoint. Source videos are grouping proxies; cross-video patient identity unknown. Holdout remains small and reused, not an independent clinical test. All 130 accepted masks retained unchanged.

Preparation: python scripts/data/rebalance_accepted.py --source SOURCE_V6 --output DESTINATION_V7
Launch: ./scripts/training/run_accepted.ps1
Tests: python scripts/training/test_training_review.py
--check-data loads every sample and runs native-resolution evaluation without optimizer steps or checkpoint output.
