# Cafe Cup Picking Improvement

The two-pass YOLO model successfully lifted **393 of 546 requested cups (71.98%)**, compared with **280 of 546 (51.28%)** for the baseline. That is **113 additional stable lifts** and a **20.70 percentage-point improvement**. Success increased at every difficulty level.

Both runs evaluated the same 546 validation request IDs across L1–L3. The baseline uses SW only. The improved model uses all four cameras, with one YOLO model detecting cups and handle points and a second detecting markings. Color filtering, marking overlap, and cross-view matching determine which cup to pick.

- Baseline run `baseline_20261129_190845_007145`. [Prediction scores](runs/baseline_20261129_190845_007145/predictions_20261129_190856_178365/prediction_scores.csv) · [Picking scores](runs/baseline_20261129_190845_007145/predictions_20261129_190856_178365/picking_20261129_191258_531772/level_scores.csv)
- Improved run `improved_20261129_085034_640133`. [Prediction scores](runs/improved_20261129_085034_640133/predictions_20261129_092925_655198/prediction_scores.csv) · [Picking scores](runs/improved_20261129_085034_640133/predictions_20261129_092925_655198/picking_20261129_093123_979111/level_scores.csv)

## Validation results

![Grouped bar charts for stable lifts and pickup points on the target cup, by difficulty and overall](improvement_figures/validation_comparison.png)

| Level | Requests | Baseline stable lifts | Improved stable lifts | Change |
| --- | ---: | ---: | ---: | ---: |
| L1 | 280 | 167 (59.64%) | 234 (83.57%) | +23.93 pp |
| L2 | 216 | 98 (45.37%) | 138 (63.89%) | +18.52 pp |
| L3 | 50 | 15 (30.00%) | 21 (42.00%) | +12.00 pp |
| **Overall** | **546** | **280 (51.28%)** | **393 (71.98%)** | **+20.70 pp** |

Stable lift success includes every request in the denominator. On a request-by-request basis, both models succeeded on 230 requests. The improved model alone succeeded on 163, the baseline alone succeeded on 50, and neither succeeded on 103.

The predicted pickup point landed on the requested cup in **431 of 546** cases for YOLO, up from **353 of 546** for the baseline (**78.94% vs. 64.65%**). L3 gained one on-target point (20 to 21) and six stable lifts (15 to 21). The two metrics capture different outcomes. [Baseline prediction scores](runs/baseline_20261129_190845_007145/predictions_20261129_190856_178365/prediction_scores.csv) · [Improved prediction scores](runs/improved_20261129_085034_640133/predictions_20261129_092925_655198/prediction_scores.csv)

## Picking outcomes

| Outcome | Baseline | Improved |
| --- | ---: | ---: |
| Stable lift of requested cup | 280 | 393 |
| Other cup lifted | 121 | 17 |
| Pick failed | 123 | 39 |
| No pick | 0 | 97 |
| Model or interface error | 22 | 0 |

The largest change among unsuccessful outcomes was the drop in wrong-cup lifts, from **121 to 17**. YOLO returned `NO_PICK` for 97 requests, including 21 of 50 in L3. The baseline’s 22 recorded errors were targets outside the robot’s public workspace. [Baseline picking records](runs/baseline_20261129_190845_007145/predictions_20261129_190856_178365/picking_20261129_191258_531772/records.json) · [Improved picking records](runs/improved_20261129_085034_640133/predictions_20261129_092925_655198/picking_20261129_093123_979111/records.json)

Mean reference-point error fell from 55.61 to 7.34 pixels in L1 and from 79.30 to 9.75 pixels in L2. Each mean uses that model’s own eligible reference pairs in its selected view (baseline/improved counts of 248/198 in L1 and 209/130 in L2). There were zero eligible reference pairs in L3. The runs compare the full systems, so the gain cannot be attributed to any one pipeline change. [Baseline prediction scores](runs/baseline_20261129_190845_007145/predictions_20261129_190856_178365/prediction_scores.csv) · [Improved prediction scores](runs/improved_20261129_085034_640133/predictions_20261129_092925_655198/prediction_scores.csv)

## Saved detection examples

These are examples saved by the two runs. The aggregate charts and tables above use the matched validation requests.

**Baseline pickup preview**

![Saved baseline camera preview with its pickup prediction](runs/baseline_20261129_190845_007145/prediction.png)

**Improved four-view pickup preview**

![Saved improved four-camera preview with detected cup and marking boxes and handle pickup points](runs/improved_20261129_085034_640133/prediction.png)

The improved run also saved separate validation prediction grids for the [cup and handle detector](runs/improved_20261129_085034_640133/cups/val_batch0_pred.jpg) and the [marking detector](runs/improved_20261129_085034_640133/markings/val_batch0_pred.jpg).
