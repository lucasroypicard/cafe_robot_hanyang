# Cafe Cup Picking Design

## Detection algorithm

The model takes one cup request and four calibrated RGB-D views of the same scene: SW, SE, NE, and NW. A request specifies a color and a pattern, such as green with a flower. The output is a pickup point in world coordinates, or `NO_PICK` with a reason. Two neural networks supply the visual evidence. The rest of the predictor uses explicit rules to decide which cup and handle belong to the request.

```text
Four RGB images ──┬─ YOLO26 Pose ── cup boxes + handle pixels
                  └─ YOLO26 Detect ── marking boxes + classes
                                      │
            Requested color ── filter cup boxes
                                      │
                Overlapping boxes ── assign markings to cups
                                      │
            Depth and calibration ── match cups between views
                                      │
           Requested pattern ── select cup and usable handle
                                      │
                   PICK (view, pixel, world XYZ) or NO_PICK
```

1. **Find cups and markings independently.** The pose model has one class, `cup`. It predicts a box and a handle keypoint with separate confidence scores. The marking model predicts a box and a class for flower, bird, leaf, or stripes. Both models receive the same four-image batch. The request comes into play during filtering.
2. **Keep cups that have the requested color.** Convert each RGB image to HSV. For each cup box, examine its center, where the cup body is more likely to dominate the pixels. Reject low-confidence boxes, boxes with insufficient color evidence, and lower-confidence duplicates. A valid cup box can survive even when its handle is hidden.
3. **Attach a marking to a cup.** The marking’s center must lie inside the cup box and at least 70% of the marking box must overlap it. The denominator is the marking box’s area because the marking is usually much smaller than the cup. If several cups qualify, prefer greater containment, then the cup whose center is closest in normalized box coordinates. Each cup keeps its highest-confidence assigned marking in that view.
4. **Match cups between cameras.** Estimate a cup body center in world XY from depth and camera calibration. When a usable handle is available, also compute its full world XYZ. A pair qualifies if the centers are within 4.8 cm or the handles are within 3.5 cm. In each other view, accept the nearest qualifying match only if it also chooses the original detection as its nearest match. This lets a view with a clear marking identify the cup and a different view supply its pickup point.
5. **Apply the pattern request and pick a handle.** A patterned cup needs its requested marking in at least one matched view. A plain cup requires zero assigned markings in its matched views. Within a group, the best usable handle has the highest product of cup and handle confidence. The group ranking compares strongest requested-marking confidence, availability of a usable handle, number of matched views, and handle score, in that order. If no group qualifies or the winning group lacks usable depth at the handle, return `NO_PICK`.

For example, a flower may be visible on a green cup in SW while its handle is usable only in SE. SW can confirm the flower through box overlap. If the two green cup boxes match in world space, the model can return the SE handle. The color filter prevents white cup boxes from contributing to the green request. A missed or occluded marking can still cause a patterned request to be rejected or a patterned cup to be considered plain.

## Notebook walkthrough

The sections below follow the order of [improved.ipynb](improved.ipynb). The dataset conventions and required output fields are documented in the [dataset guide](DATASET_GUIDE.txt).

### 0. Project setup

The first code cell tries to import `google.colab.drive`. In Colab it mounts Drive, sets `PROJECT_DIR` to the configured project folder, and uses `/content/dataset` for extracted data. In local Jupyter it uses the current working directory and its `dataset/` subdirectory. The cell checks for `requirements.txt` to catch a wrong project path. It looks for `dataset.zip` in the project folder and then in its parent. If the extracted directory has `index.json`, it passes `None` as the archive and reuses the existing data.

The install cell invokes `sys.executable -m pip`, so packages go into the interpreter running the notebook. It reads the PyBullet requirement from `requirements.txt`. The first pip command accepts a compatible installed version or a binary wheel from `wheels/`. If that fails, `pip wheel` prefers a downloadable wheel and can build one from source. The cell saves the wheel in `wheels/`, retries installation from that directory, installs the remaining requirements, and refreshes Python’s import caches.

In Colab, `wheels/` is inside the project folder on Google Drive, so the saved wheel survives a runtime restart. A fresh runtime can install the cached wheel and skip the PyBullet build delay, provided the wheel is compatible with that runtime.

The final setup cell adds the project directory to Python’s import path and calls `prepare_dataset`. It sets the cup checkpoint path and creates a timestamped run path under `runs/`. `POSE_DATA_DIR` holds the generated YOLO datasets. In Colab it points to runtime disk so training reads images locally, while run outputs and checkpoints stay under the Drive project. [Dataset setup helper](common/data_setup.py)

### 1. Offline prediction

The `cafe.inference` cell contains the code needed by the evaluator. `Predictor` loads `weights/improved_cups.torchscript` plus `improved_markings.torchscript` from beside it. `load_yolo` uses `torch.jit.load`, puts the model into evaluation mode, and reads `config.txt` from the export. It checks the task, class names, four-image batch size, end-to-end output mode, and the pose model’s single `[x, y, confidence]` keypoint. This is also where the input size comes from. The tagged code runs from the local weights without downloading models or mounting Drive.

`predict` requires all four camera keys. It stacks the RGB arrays in `VIEWS` order, changes the layout to batch × channels × height × width, and scales pixel values to 0–1. `detect_batch` resizes to the checkpoint’s input size if needed, runs the model, checks the output shape, then scales boxes and keypoints back to the original image size. Boxes use `[x0, y0, x1, y1]` corners. The marking rows have six values (box, confidence, and class ID). The cup rows add three values for the handle.

| Helper or rule | What the code does |
| --- | --- |
| `central_bounds`, `contains_color` | Insets the box by 23% from each edge for the HSV check. Red, yellow, green, and blue use hue bands with saturation and brightness checks and require at least 30% matching pixels. Black and white use low saturation and brightness thresholds, with minimum pixel fractions of 15% and 45%. |
| `intersection_area`, `box_area` | Compute rectangle areas used for two decisions. Duplicate cup suppression uses intersection over union above 0.65. Marking assignment uses intersection divided by marking area. |
| `world_from_depth` | Solves `K @ ray = [u, v, 1]`, multiplies the ray by optical-axis depth in meters, and applies the rotation and translation from `camera_to_world`. |
| `point_from_depth` | Rounds a handle to an image pixel and reads depth as `depth[v, u]`. Invalid, non-finite, or nonpositive depth causes rejection, as does a transformed point outside the configured robot workspace. |
| `cup_center` | Insets the box by 30%, takes the 40th percentile of valid depth, and uses the median pixel among samples within 1.5 cm of that depth. It shifts the projected surface point 3.4 cm away from the camera in XY to approximate the cup axis. |
| `match_distance` | Divides the center and handle distances by their respective thresholds and uses the smaller available value. A result of 1 or less qualifies for the mutual nearest-neighbor check. Missing both positions gives infinite distance. |

`by_view` holds the filtered cup detections and their geometry. Each record stores the cup box, optional 2D handle, optional world-space grasp, estimated center, score, and assigned marking. Cup, marking, and handle confidences must be at least 0.10, 0.15, and 0.25 respectively. A handle must also fall inside its cup box. The cross-view loop starts a group from each surviving cup and checks the other views against that starting detection.

A `PICK` response contains `selected_view`, `pixel_uv`, `world_xyz_m`, and the selected cup’s `bbox_xyxy`. Passing `include_views=True` adds the winning group's boxes and handle predictions for plotting. A plotted handle can lack usable depth. A `NO_PICK` response includes the reason and, when a cup matched but lacked usable handle depth, may still include its detections for inspection.

### 2. Train and export

**Configuration.** With `TRAIN_MODEL = False`, the label and training functions are defined, and the existing checkpoints are used. With it enabled, the notebook installs the pinned Ultralytics package and starts from `yolo26n-pose.pt` and `yolo26n.pt`. The checked-in settings use 512-pixel images, an epoch limit of 60 **per model**, batch size 8, and seed 17. `DEVICE` selects CUDA if available, otherwise CPU. `MAX_LEVEL` sets the inspection and evaluation scope. Dataset export uses all three levels for training and validation.

**Handle labels.** `handle_keypoint` uses `reference_uv` when `coordinate_loss_valid` is true. Otherwise it extracts handle pixels (`parts == 2`). A distance transform measures how far each handle pixel lies from the mask boundary. The function takes pixels at least half the maximum distance from the boundary and chooses the one closest to the visible handle’s centroid. When no handle is visible, the label retains the cup box and has a keypoint visibility flag of zero.

**Marking labels.** The dataset supplies a pattern name and visibility flag. `marking_bbox` estimates a box from the scene’s RGB values and body mask (`parts == 1`):

1. Crop to the annotated cup box and erode the body mask with a 7×7 kernel to remove pixels near its boundary.
2. Compute grayscale intensity and estimate nearby body brightness using a Gaussian blur normalized by the blurred body mask. Look for darker contrast on white cups and brighter contrast on other colors.
3. Keep pixels with contrast above 13, ignore connected components smaller than four pixels, and require at least 12 surviving pixels. Form the marking box from the 2nd and 98th coordinate percentiles, add a small padding, and clip it to the cup box.

The marking box is an approximation. A low-contrast print may be missed, and a specular highlight or shadow may contribute pixels to a label.

**Dataset export.** `export_yolo_datasets` reads the provided train and validation split and groups requests by scene so a scene-view image gets one label file containing all its available cup annotations. It creates separate image and label trees for cups and markings. `yolo_box` converts pixel corners to normalized center, width, and height. Cup labels use class `0` and append the normalized handle and its visibility flag. The marking dataset adds rows for visible non-plain markings where an estimated box exists. Empty label files supply background examples. The exporter counts marking boxes by class and checks that each split covers all four classes. Each tree gets a `data.yaml` with its paths and class names. The cup YAML also declares one keypoint with three values and maps that keypoint to itself under horizontal flips.

**Training and export.** The training cell fits the cup pose model and then the marking detector. It uses the configured batch size, CUDA mixed precision when available, zero data loader workers, mosaic probability 0.25, and disables hue jitter. It reopens the best validation checkpoint for each model and exports a four-image TorchScript model using CPU export and `nms=False`. It stages both files before replacing their destinations in `weights/`. Training logs and native checkpoints stay in the run’s `cups/` and `markings/` subdirectories.

### 3. Inspect one validation request

The preview first checks both checkpoint paths and creates a `Predictor`. With `SAMPLE_ID = None`, it randomly chooses among unique validation scenes through `MAX_LEVEL`, then chooses a request from that scene. Set a specific sample ID to reproduce a case. `load_observations` reads the four RGB images, depth maps, masks of valid depth, and calibration. `parse_request` supplies the requested color and pattern. The cell calls `predict(..., include_views=True)` and checks the returned format before displaying it. [Observation loader](common/public_io.py)

The next cell creates a 2×2 figure. Magenta boxes show the matched cups, cyan boxes show assigned markings, and magenta crosses show predicted handle points. The view that supplies the 3D grasp is labeled **Selected**. The cell saves `prediction.png` under the run path and displays the same file inline.

The robot demo uses `sample["sample_id"]` from the preview, so rerunning the preview changes the request used by the demo. When `RUN_ROBOT_DEMO` is enabled, `visualize_picking` reruns inference for that request, converts the prediction to a robot command, and records the simulation in a timestamped `demos/` subdirectory. The demo’s cyan target outline comes from validation annotations after prediction. In the four-view preview, cyan denotes a predicted marking box. [Robot demo helper](common/visualization.py)

### 4. Compare with the baseline

With either `RUN_VALIDATION` or `RUN_PICKING` enabled, `evaluate_predictions` runs the predictor on every validation request through `MAX_LEVEL`. It saves `predictions.json`, `prediction_details.csv`, `prediction_scores.csv`, and `prediction_summary.json`. The prediction scores measure whether the pixel lands on the annotated target cup and, when the selected view has an eligible reference point, the pixel distance to that reference.

With `RUN_PICKING = True`, a second stage passes the saved predictions to the shared robot simulation with two workers and writes the picking scores under the prediction directory. The predictor supplies the 3D target. The shared adapter and controller turn it into a grasp and execute the lift. Success requires stably lifting the requested cup. A wrong cup, failed pick, rejected request, or model error counts against the success rate. The notebook runs the improved model only in this section. The baseline runs separately in `baseline.ipynb`, and the saved comparison is in `IMPROVEMENT.md`. [Evaluation code](common/validation.py) · [Robot adapter](robot/adapter.py) · [Run comparison](IMPROVEMENT.md)

For grading, [submission.json](submission.json) names `weights/improved_cups.torchscript` as the improved checkpoint. The predictor resolves `improved_markings.torchscript` from the same directory, so both exported weights are needed.
