import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import time
from ultralytics import YOLO
from collections import defaultdict

# Load Model
model = YOLO('yolo11l.pt')
class_list = model.names

# Load Video
cap = cv2.VideoCapture('./test videos/test video_1.mp4')

# Video properties
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Output video
output_path = 'output_video.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Two Lines for Speed Calculation
line1_y = 360
line2_y = 460
real_distance = 10   # meters
speed_limit = 60    # km/h

# Counting
class_counts = defaultdict(int)
crossed_ids = set()

# Speed tracking
speed_start_time = {}
vehicle_speed = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=[1,2,3,5,6,7])

    vehicle_on_screen = 0

    if results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        class_indices = results[0].boxes.cls.int().cpu().tolist()

        vehicle_on_screen = len(track_ids)

        # Draw Speed Lines
        cv2.line(frame, (690, line1_y), (1130, line1_y), (0,255,0), 3)
        cv2.line(frame, (690, line2_y), (1130, line2_y), (0,0,255), 3)

        for box, track_id, class_idx in zip(boxes, track_ids, class_indices):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            class_name = class_list[class_idx]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)

            current_time = time.time()

            # Start timing
            if track_id not in speed_start_time and abs(cy - line1_y) < 5:
                speed_start_time[track_id] = current_time

            # Stop timing and calculate speed
            if track_id in speed_start_time and track_id not in vehicle_speed and abs(cy - line2_y) < 5:
                time_taken = current_time - speed_start_time[track_id]
                speed = (real_distance / time_taken) * 3.6
                vehicle_speed[track_id] = speed

            # Show Speed
            if track_id in vehicle_speed:
                speed = vehicle_speed[track_id]

                color = (255,255,0)
                label = f"{int(speed)} km/h"

                # Speed limit violation
                if speed > speed_limit:
                    label = "OVERSPEED"
                    color = (0,0,255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 3)

                cv2.putText(frame, label, (x1, y1-30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.putText(frame, f"ID:{track_id} {class_name}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            # Counting
            if cy > line2_y and track_id not in crossed_ids:
                crossed_ids.add(track_id)
                class_counts[class_name] += 1

    # Traffic Density
    if vehicle_on_screen < 10:
        traffic = "LOW"
        t_color = (0,255,0)
    elif vehicle_on_screen < 20:
        traffic = "MEDIUM"
        t_color = (0,255,255)
    else:
        traffic = "HIGH"
        t_color = (0,0,255)

    cv2.putText(frame, f"Traffic: {traffic}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, t_color, 3)

    # Display Counts
    y_offset = 90
    for cname, count in class_counts.items():
        cv2.putText(frame, f"{cname}: {count}", (50, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        y_offset += 30

    out.write(frame)
    cv2.imshow("Smart Traffic Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video saved as", output_path)

