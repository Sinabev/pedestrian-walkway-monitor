Düldül | Walkway Non-Compliance Detection
Computer vision and multi-object tracking for industrial pedestrian safety  
METU Electrical and Electronics Engineering — Senior Design Project, 2024–2025
![Indoor laboratory tracking demonstration](media/tracking-preview.gif)
Watch the 19-second laboratory recording (MP4) · Full-resolution demonstration still
In the laboratory demonstration, pedestrians move through a marked walkway. Green bounding boxes indicate compliant pedestrians; red boxes with tracking IDs identify pedestrians outside the permitted area. The yellow contour marks the calibrated walkway. The video documents the senior design team’s laboratory experiment.
Why a detector alone is not enough
Industrial facilities often mark pedestrian paths to separate people from vehicle routes and equipment. A conventional camera can show whether someone is in the area, but identifying a violation requires additional information: the geometry of the permitted route, the position of the pedestrian on the ground, and the time for which the violation persists. Simply counting detections in each frame cannot distinguish a single ongoing violation from a succession of unrelated detections.
Düldül combines a pretrained person detector, polygon-based spatial classification and multi-object tracking to turn video frames into interpretable safety events. The local computer-vision application in this repository is concerned with one calibrated camera view at a time. It accepts a video file, a webcam or an RTSP stream, displays the classification of detected pedestrians, and exports an annotated video and numerical violation records.
The detection and tracking application runs locally and exports structured events without requiring a cloud account.
From a video frame to a violation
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
1. Person detection
Person detection uses Ultralytics YOLO11m (`yolo11m.pt`) with a confidence threshold of 0.5. Inference is restricted to COCO class 0 (person). For each detection, the network returns bounding-box coordinates and a confidence score. The application uses pretrained weights directly, so no additional network training is required.
A smaller checkpoint, `yolo11n.pt`, is a practical option for testing on a CPU. Use the same model, input resolution and hardware when comparing measured detector performance.
2. Walkway geometry
An operator marks the safe region on the first frame with the mouse. The polygon can follow a curved or irregularly shaped path; a rectangular detection region is not required. The coordinates remain in the native video frame and are saved as `walkway.json` for future runs. The same file can also be supplied by an external calibration procedure.
For a person bounding box `(x_min, y_min, x_max, y_max)`, the representative ground point is
`p = ((x_min + x_max) / 2, y_max)`.
Testing the center of the whole bounding box would include the upper body, which can extend outside the path in a perspective view even when the person's feet are inside it. The bottom-center point is a more useful approximation of the ground contact position. OpenCV's `pointPolygonTest` returns a positive value inside the polygon, zero on its boundary and a negative value outside. In this application, points on the boundary are considered compliant.
3. Tracking non-compliant pedestrians
Only detections outside the walkway are passed to SORT (Simple Online and Realtime Tracking), to track walkway violations rather than compliant pedestrians. Each track uses a constant-velocity Kalman filter. Its state contains the bounding-box center, area, aspect ratio and their modeled velocities. At the next frame, the predicted position is compared with the new detections using Intersection over Union:
`IoU = area(intersection) / area(union)`.
The Hungarian assignment algorithm associates the predictions and observations. Matched tracks are corrected with the new measurements; unmatched tracks are aged and eventually removed. This avoids assigning a new ID at every frame and supports multiple pedestrians violating the walkway at the same time.
Parameter	Value
YOLO confidence threshold	0.5
SORT minimum consecutive hits	3
SORT association IoU threshold	0.3
SORT maximum track age	30 frames
Event disappearance grace period	30 frames (configurable)
4. Violation timing and records
An event begins when an outside track is reported. The application stores its first and last observed time and tolerates a short disappearance before closing it. The reported duration is the difference between those observation times, rather than the elapsed processing time or the grace period. For a video file, timing is based on the frame index and nominal frame rate. A live camera uses a monotonic clock. For variable-frame-rate footage, the nominal-frame-rate estimate is approximate.
An event still open when the recording ends is retained with a distinct `recording_ended` status. This avoids losing observations at the end of a clip. The track ID is a temporary identifier for a single observation session, not a person's identity. Optional local image crops are disabled by default.
Laboratory evaluation
The senior design team evaluated detection in two-person trials at 15 m indoors and 30 m outdoors (December 2024). The recorded detection ratios were approximately 99.95% indoors and 90.6% outdoors. Detection ratio is the number of detected persons divided by twice the number of frames; it is distinct from precision or recall. These measurements describe the laboratory trials, not a benchmark of the default YOLO11m checkpoint in this repository.
The same presentation compared measured violation duration against a chronometer in five indoor trials:
Trial	Reference (s)	System (s)	Difference (s)
1	1.73	1.92	+0.19
2	4.31	4.55	+0.24
3	5.63	6.07	+0.44
4	7.59	7.78	+0.19
5	12.94	12.72	−0.22
The mean absolute timing error across the five recorded trials is 0.256 s. These measurements quantify timing performance for the tested indoor scenario; they are not a general accuracy guarantee. Source: Düldül senior design presentation, slides 17–18, December 2024.
Run the application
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
Left-click the walkway boundary points in order, right-click to finish the polygon, then press Enter. Press R to reset the selection or Esc to exit. If weights are not installed locally, Ultralytics downloads them on first use. Select `--weights yolo11m.pt` for the default model or `--weights yolo11n.pt` for a lighter CPU configuration. A CUDA-enabled environment can use `--device 0`.
The laboratory recording in `media/` already contains detection overlays. For an inference trial, use unannotated fixed-camera footage with permission, such as People Waiting To Cross The Street On The Pedestrian Lane by 8 K (Pexels), and calibrate the walkway polygon for that camera view.
For a new camera, use `--video 0` or supply its RTSP URL locally. Never commit camera passwords. After calibration, reproduce a run without a display:
```bash
python monitor.py --video input.mp4 --polygon results/walkway.json --headless --weights yolo11n.pt --output run2
```
Output	Meaning
`annotated.mp4`	Processed video with the walkway, bounding boxes and active violation count
`walkway.json`	Calibration polygon in source-frame pixel coordinates
`total_positive_detections.csv`	Frame number and detected person count
`tracking_durations.csv`	Track ID, observed duration, timing and completion status
`violations.json`	Structured local event export
Implementation and verification
`monitor.py` implements video acquisition, YOLO inference, interactive polygon calibration, compliant/non-compliant classification, violation timing and annotated video export. `sort.py` implements SORT-compatible tracking using a constant-velocity Kalman filter, IoU-based association and Hungarian assignment, following the published algorithm.
`tests/` contains six tracker/geometry unit tests and an integration test for reading and writing actual video frames and exporting a controlled violation event. The latter substitutes controlled detector observations in the test only. Run:
```bash
python -m unittest discover -s tests -v
```
The seven software tests cover tracker behavior, geometry, video I/O and controlled event export. The integration test uses controlled bounding-box observations, so it measures the downstream tracking and logging path independently of neural-network inference. Detector performance depends on camera perspective, lighting, occlusion and model configuration. This is a research prototype for compliance monitoring, not a certified safety interlock.
Project context and references
Düldül is a METU Electrical and Electronics Engineering senior design team project (2024–2025). This repository covers the pedestrian detection and tracking subsystem. Laboratory media and measurement tables are from the team’s project presentation.
A. Bewley et al., Simple Online and Realtime Tracking, IEEE ICIP 2016, paper.
Ultralytics YOLO11, pretrained person detection.
OpenCV, video I/O, polygon testing and visualization.
