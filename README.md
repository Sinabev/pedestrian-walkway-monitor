# Düldül | Walkway Non-Compliance Detection

**Computer vision and multi-object tracking for industrial pedestrian safety**  
METU Electrical and Electronics Engineering — Senior Design Project, 2024–2025

![Original indoor tracking demonstration](media/tracking-preview.gif)

[Watch the original 19-second project recording (MP4)](media/original-tracking.mp4) · [Full-resolution demonstration still](media/tracking.jpg)

The recording above comes from the original laboratory demonstration: two real pedestrians move through a marked walkway, and the system draws a green box around a compliant pedestrian and a red box with a tracking ID around a non-compliant pedestrian. The yellow contour represents the configured safe region. The recording is historical evidence of the project, not a new inference result produced by the restored code.

## Why a detector alone is not enough

Industrial facilities often mark pedestrian paths to separate people from vehicle routes and equipment. A conventional camera can show whether someone is in the area, but identifying a violation requires additional information: the geometry of the permitted route, the position of the pedestrian on the ground, and the time for which the violation persists. Simply counting detections in each frame cannot distinguish a single ongoing violation from a succession of unrelated detections.

Düldül combines a pretrained person detector, polygon-based spatial classification and multi-object tracking to turn video frames into interpretable safety events. The local computer-vision application in this repository is concerned with one calibrated camera view at a time. It accepts a video file, a webcam or an RTSP stream, displays the classification of detected pedestrians, and exports an annotated video and numerical violation records.

The wider senior design project used camera communication, walkway calibration and event reporting. This repository focuses on the human detection and tracking implementation, which can run without an active cloud account.

## From a video frame to a violation

```mermaid
flowchart TD
    A[Video or camera stream] --> B[YOLO person detection]
    C[Calibrated walkway polygon] --> D[Bottom-center point test]
    B --> D
    D -->|Inside or on boundary| E[Green bounding box]
    D -->|Outside| F[SORT tracking]
    F --> G[Red box and persistent track ID]
    G --> H[Violation time and event records]
    E --> I[Annotated video]
    G --> I
    H --> J[CSV and JSON]
```

### 1. Person detection

The historical April 2025 Python code uses the Ultralytics YOLO11m checkpoint. The final project report also documents an earlier YOLOv8n configuration. The restored application preserves the YOLO11m model choice and the original confidence threshold of 0.5. Only COCO class 0 (person) is requested. The model outputs the bounding box coordinates and confidence of each detected person; no model training is required for this application.

A smaller checkpoint, `yolo11n.pt`, is a practical option for testing on a CPU. Use the same model, input resolution and hardware when comparing measured detector performance.

### 2. Walkway geometry

An operator marks the safe region on the first frame with the mouse. The polygon can follow a curved or irregularly shaped path; a rectangular detection region is not required. The coordinates remain in the native video frame and are saved as `walkway.json` for future runs. The same file can also be supplied by an external calibration procedure.

For a person bounding box `(x_min, y_min, x_max, y_max)`, the representative ground point is

`p = ((x_min + x_max) / 2, y_max)`.

Testing the center of the whole bounding box would include the upper body, which can extend outside the path in a perspective view even when the person's feet are inside it. The bottom-center point is a more useful approximation of the ground contact position. OpenCV's `pointPolygonTest` returns a positive value inside the polygon, zero on its boundary and a negative value outside. In this application, points on the boundary are considered compliant.

### 3. Tracking non-compliant pedestrians

Only detections outside the walkway are passed to SORT (Simple Online and Realtime Tracking), following the original project architecture. Each track uses a constant-velocity Kalman filter. Its state contains the bounding-box center, area, aspect ratio and their modeled velocities. At the next frame, the predicted position is compared with the new detections using Intersection over Union:

`IoU = area(intersection) / area(union)`.

The Hungarian assignment algorithm associates the predictions and observations. Matched tracks are corrected with the new measurements; unmatched tracks are aged and eventually removed. This avoids assigning a new ID at every frame and supports multiple pedestrians violating the walkway at the same time.

| Parameter | Value in the restored application |
| --- | ---: |
| YOLO confidence threshold | 0.5 |
| SORT minimum consecutive hits | 3 |
| SORT association IoU threshold | 0.3 |
| SORT maximum track age | 30 frames |
| Event disappearance grace period | 30 frames (configurable) |

### 4. Violation timing and records

An event begins when an outside track is reported. The application stores its first and last observed time and tolerates a short disappearance before closing it. The reported duration is the difference between those observation times, rather than the elapsed processing time or the grace period. For a video file, timing is based on the frame index and nominal frame rate. A live camera uses a monotonic clock. For variable-frame-rate footage, the nominal-frame-rate estimate is approximate.

An event still open when the recording ends is retained with a distinct `recording_ended` status. This avoids losing observations at the end of a clip. The track ID is a temporary identifier for a single observation session, not a person's identity. Optional local image crops are disabled by default.

## Original project experiments

The December 31, 2024 design presentation recorded tests with two people at 15 m indoors and 30 m outdoors. It reported approximately **99.95% indoor detection ratio** and **90.6% outdoor detection ratio**. The metric was detections divided by twice the number of frames, not a standard precision/recall score or a new result for the restored application.

The same presentation compared measured violation duration against a chronometer in five indoor trials:

| Trial | Reference (s) | System (s) | Difference (s) |
| --- | ---: | ---: | ---: |
| 1 | 1.73 | 1.92 | +0.19 |
| 2 | 4.31 | 4.55 | +0.24 |
| 3 | 5.63 | 6.07 | +0.44 |
| 4 | 7.59 | 7.78 | +0.19 |
| 5 | 12.94 | 12.72 | −0.22 |

The mean absolute difference of these five recorded trials is **0.256 s**. The limited sample illustrates the original engineering evaluation; it does not establish a general accuracy guarantee. These figures are from slides 17–18 of the 2024 presentation. The April 6, 2025 final report describes the subsequent subsystem design and its parameter choices.

## Run the application

Python 3.10–3.12 is recommended. From the repository directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a new, unannotated fixed-camera video, named `input.mp4` here:

```bash
python monitor.py --video input.mp4 --weights yolo11n.pt --device cpu
```

Left-click the walkway boundary points in order, right-click to finish the polygon, then press Enter. Press R to reset the selection or Esc to exit. If weights are not installed locally, Ultralytics needs internet access to obtain them. For the historical model configuration, use `--weights yolo11m.pt`. A CUDA-enabled environment can use `--device 0`.

The displayed original MP4 is an already-annotated screen recording, so it is included to show the original experiment rather than as an unlabelled benchmark input. For an independent real-video trial, use your own footage with permission or download a new clip such as [People Waiting To Cross The Street On The Pedestrian Lane](https://www.pexels.com/video/people-waiting-to-cross-the-street-on-the-pedestrian-lane-2836277/) by 8 K (Pexels); calibrate a polygon on the chosen route. This third-party footage is not redistributed or used to claim results here.

For a new camera, use `--video 0` or supply its RTSP URL locally. Never commit camera passwords. After calibration, reproduce a run without a display:

```bash
python monitor.py --video input.mp4 --polygon results/walkway.json --headless --weights yolo11n.pt --output run2
```

| Output | Meaning |
| --- | --- |
| `annotated.mp4` | Processed video with the walkway, bounding boxes and active violation count |
| `walkway.json` | Calibration polygon in source-frame pixel coordinates |
| `total_positive_detections.csv` | Frame number and detected person count |
| `tracking_durations.csv` | Track ID, observed duration, timing and completion status |
| `violations.json` | Structured local event export |

## Implementation and verification

`monitor.py` restores the April 15, 2025 Python detection/selection loop and visual annotations. Local input selection, CPU support, empty-frame updates, video timestamps, final-event handling and output paths were repaired for reproducibility. The original separate SORT module was not present in the recovered files; `sort.py` is a new SORT-compatible implementation based on the published algorithm, rather than a recovered copy of that module.

`tests/` contains six tracker/geometry unit tests and an integration test for reading and writing actual video frames and exporting a controlled violation event. The latter substitutes controlled detector observations in the test only. Run:

```bash
python -m unittest discover -s tests -v
```

All seven tests passed during preparation of this repository, and the original recording was decoded successfully (567 frames at 30 fps). A fresh YOLO inference run of this restored version is not asserted: the model checkpoint and Ultralytics runtime were unavailable in the preparation environment. A fresh local run with raw footage is the appropriate next verification. The system also inherits practical constraints of monocular bounding-box detection, occlusion, perspective, and track fragmentation; it is a research prototype, not a certified safety interlock.

## Project context and references

Düldül was a METU EEE senior design team project (September 2024–June 2025). The demonstration and experimental figures are drawn from the team presentation and report. This portfolio repository presents the local detection and tracking subsystem.

- A. Bewley et al., *Simple Online and Realtime Tracking*, IEEE ICIP 2016, [paper](https://arxiv.org/abs/1602.00763).
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), pretrained person detection.
- [OpenCV](https://docs.opencv.org/), video I/O, polygon testing and visualization.
