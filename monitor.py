import cv2
from sort import Sort
import numpy as np
import logging
import time
import argparse
import json
from pathlib import Path
import csv

# Run the local video-processing subsystem independently of cloud services.
parser = argparse.ArgumentParser(description="Düldül walkway non-compliance detection")
parser.add_argument("--video", required=True, help="Unannotated video file, camera index or RTSP URL")
parser.add_argument("--weights", default="yolo11m.pt")
parser.add_argument("--device", default="cpu")
parser.add_argument("--polygon", type=Path, help="JSON list of [x, y] points in source-frame coordinates")
parser.add_argument("--output", type=Path, default=Path("results"))
parser.add_argument("--headless", action="store_true", help="Save annotated video without opening a window (requires --polygon)")
parser.add_argument("--grace-frames", type=int, default=30)
parser.add_argument("--save-crops", action="store_true", help="Save local violation crops; use only with permission")
args = parser.parse_args()
if args.headless and not args.polygon:
    parser.error("--headless requires --polygon")
if args.grace_frames < 0:
    parser.error("--grace-frames must be nonnegative")
source = int(args.video) if args.video.isdecimal() else args.video
args.output.mkdir(parents=True, exist_ok=True)
total_positives_csv = args.output / "total_positive_detections.csv"
tracking_durations_csv = args.output / "tracking_durations.csv"
output_video_dir = args.output / "Violations"
if args.save_crops:
    output_video_dir.mkdir(exist_ok=True)
for path, fields in [(total_positives_csv, ["frame", "people"]), (tracking_durations_csv, ["track_id", "duration_s", "start_s", "last_seen_s", "status"])]:
    with path.open("w", newline="") as file:
        csv.writer(file).writerow(fields)
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)
cap = cv2.VideoCapture(source)
success, first_frame = cap.read()
if not success:
    cap.release()
    raise SystemExit("Cannot read video source.")
frame_height, frame_width = first_frame.shape[:2]
resize_width, resize_height = frame_width, frame_height
fps = cap.get(cv2.CAP_PROP_FPS)
is_file = isinstance(source, str) and Path(source).is_file()
if not np.isfinite(fps) or fps <= 0:
    if is_file:
        cap.release()
        raise SystemExit("Video frame rate is unavailable.")
    fps = 30.0
print("Actual Frame Width x Height:", frame_width, "x", frame_height)
# Load the same detector as the recovered April 2025 source.
from ultralytics import YOLO
chosen_model = YOLO(args.weights)
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

# Variables for mouse selection
area = []
is_drawing = False
finalized = False

# Mouse callback function
def select_area(event, x, y, flags, param):
    global area, is_drawing, finalized

    if event == cv2.EVENT_LBUTTONDOWN:
        if not finalized:
            is_drawing = True
            area.append((x, y))
    elif event == cv2.EVENT_MOUSEMOVE:
        if is_drawing and not finalized:
            area[-1] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        if is_drawing and not finalized:
            is_drawing = False
            area.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Right-click to finalize the selection
        if len(area) >= 3:
            finalized = True

# Choose the same polygon interactively or reuse previously calibrated coordinates.
if args.polygon:
    walkway_area = np.asarray(json.loads(args.polygon.read_text()), dtype=np.int32)
else:
    cv2.namedWindow("Select Area", cv2.WINDOW_KEEPRATIO)
    cv2.setMouseCallback("Select Area", select_area)
    while True:
        frame = first_frame.copy()
        if area:
            cv2.polylines(frame, [np.array(area, np.int32)], isClosed=finalized, color=(255, 0, 255), thickness=2)
            for point in area:
                cv2.circle(frame, point, 5, (0, 255, 0), -1)
        cv2.imshow("Select Area", frame)
        key = cv2.waitKey(20) & 0xFF
        if finalized and key in (10, 13):
            break
        if key == 27:
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit("Selection cancelled.")
        if key in (ord('r'), ord('R')):
            area.clear()
            finalized = False
    cv2.destroyWindow("Select Area")
    walkway_area = np.array(area, np.int32)
if walkway_area.ndim != 2 or walkway_area.shape[1] != 2 or len(walkway_area) < 3 or cv2.contourArea(walkway_area) <= 0:
    raise SystemExit("Invalid walkway polygon: select at least three non-collinear points.")
if np.any(walkway_area < 0) or np.any(walkway_area[:, 0] >= frame_width) or np.any(walkway_area[:, 1] >= frame_height):
    raise SystemExit("Walkway polygon is outside the input frame.")
(args.output / "walkway.json").write_text(json.dumps(walkway_area.tolist(), indent=2))
writer = cv2.VideoWriter(str(args.output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
if not writer.isOpened():
    cap.release()
    raise SystemExit("Cannot create annotated.mp4; check OpenCV video codec support.")
frame_number = 0
clock_start = time.monotonic()
events = []
tracked_people = {}


track_frame_width = 200
track_frame_height = 400


# Main loop for detection and tracking
while True:
    if frame_number == 0:
        success, frame = True, first_frame.copy()
    else:
        success, frame = cap.read()
    if not success:
        break
    timestamp = frame_number / fps if is_file else time.monotonic() - clock_start
    frame_number += 1

    # Resize frame
    frame = cv2.resize(frame, (resize_width, resize_height))


    # Runs YOLO to detect pedestrians (class 0) with a confidence threshold of 0.5
    results = chosen_model.predict(frame, classes=[0], conf=0.5, device=args.device, verbose=False)
    violation_detections = []

    total_people = []

    # Draw the walkway area
    cv2.polylines(frame, [walkway_area], True, (0, 255, 255), 2)


    for result in results:
        for box in result.boxes:
            x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()  # Bounding box for the detected person
            conf = box.conf[0].cpu().numpy()  # Confidence score for the detected person
            
            # Check if the bottom-center of the bounding box is within the walkway area
            in_walkway = cv2.pointPolygonTest(walkway_area, (int((int(x_min) + int(x_max)) / 2), int(y_max)), False)
            total_people.append(box)
            # in_walkway >= 0 if the person is inside the walkway
            if in_walkway >= 0:
                cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)
            # in_walkway < 0 if the person is outside the walkway
            else:
                violation_detections.append([x_min, y_min, x_max, y_max, conf])
    

    # Write only the number of violations to the CSV
    with open(total_positives_csv, mode='a', newline='') as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([frame_number, len(total_people)])


    # Convert to NumPy array (required by SORT)
    violation_detections = np.asarray(violation_detections, dtype=float).reshape(-1, 5)
    # Age unmatched tracks even when no pedestrians violate the boundary.
    tracked_objects = tracker.update(violation_detections)


    # IDs of people currently outside the walkway in the current frame
    people_outside_walkway = [] 


    # Draw tracking results on the frame
    for obj in tracked_objects:
        x_min, y_min, x_max, y_max, track_id = obj
        track_id = int(track_id)
        cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 0, 255), 2)
        cv2.putText(frame, f"ID: {int(track_id)}", (int(x_min), int(y_min) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.circle(frame, (int((int(x_min)+int(x_max))/2), int(y_max)), 4, (255,0,0),-1)
        

        people_outside_walkway.append(track_id)


        if track_id not in tracked_people:
            tracked_people[track_id] = {"start_time": timestamp, "last_seen": timestamp, "missed_frames": 0}
            if args.save_crops:
                x1, y1 = max(0, int(x_min)-50), max(0, int(y_min)-50)
                x2, y2 = min(resize_width, int(x_max)+50), min(resize_height, int(y_max)+50)
                crop = frame[y1:y2, x1:x2]
                if crop.size:
                    cv2.imwrite(str(output_video_dir / f"trackID_{track_id}_violation.jpg"), cv2.resize(crop, (track_frame_width, track_frame_height)))
            print(f"Walkway Violation Detected --> Person ID: {track_id} at {timestamp:.2f} sec")
        else:
            tracked_people[track_id]["missed_frames"] = 0
            tracked_people[track_id]["last_seen"] = timestamp

    # The grace period handles temporary missed detections but is not included in duration.
    tracks_to_remove = []
    for track_id in list(tracked_people):
        if track_id not in people_outside_walkway:
            tracked_people[track_id]["missed_frames"] += 1
            if tracked_people[track_id]["missed_frames"] > args.grace_frames:
                tracks_to_remove.append(track_id)
    for track_id in tracks_to_remove:
        state = tracked_people.pop(track_id)
        duration = round(state["last_seen"] - state["start_time"], 3)
        events.append({"person_id": track_id, "violation_duration": duration, "start_s": state["start_time"], "last_seen_s": state["last_seen"], "status": "track_lost"})
        print(f"Violation Ended --> Person ID: {track_id} / Violation Duration: {duration} sec")

    cv2.putText(frame, f"Violations: {len(tracked_people)}", 
                (10, frame.shape[0] - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, 
                (255, 0, 0), 
                2)
    

    writer.write(frame)
    if not args.headless:
        display_width = min(1920, frame_width)
        display_height = int(display_width / frame_width * frame_height)
        display_frame = cv2.resize(frame, (display_width, display_height))
        cv2.namedWindow("Tracking", cv2.WINDOW_KEEPRATIO)
        cv2.imshow("Tracking", display_frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
writer.release()
if not args.headless:
    cv2.destroyAllWindows()
# Do not silently drop violations that remain open when the video ends.
for track_id, state in tracked_people.items():
    events.append({"person_id": track_id, "violation_duration": round(state["last_seen"]-state["start_time"], 3), "start_s": state["start_time"], "last_seen_s": state["last_seen"], "status": "recording_ended"})
with tracking_durations_csv.open("a", newline="") as file:
    csv_writer = csv.writer(file)
    for e in events:
        csv_writer.writerow([e["person_id"], e["violation_duration"], e["start_s"], e["last_seen_s"], e["status"]])
(args.output / "violations.json").write_text(json.dumps(events, indent=2))
print(f"Processed {frame_number} frames; saved {len(events)} violation records in {args.output}")
