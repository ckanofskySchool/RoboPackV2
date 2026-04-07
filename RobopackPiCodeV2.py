import argparse
import multiprocessing
import queue
import sys
import threading
from functools import lru_cache
from collections import defaultdict

import cv2
import numpy as np

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import (NetworkIntrinsics,
                                      postprocess_nanodet_detection)


# ============================================================================
# SIMPLE TRACKER CLASS - No external dependencies needed!
# ============================================================================

class SimpleTracker:
    """
    Lightweight person tracker using IoU (Intersection over Union) matching.
    Maintains track IDs across frames and handles occlusions.
    """
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Args:
            max_age: Frames to keep track alive without detection (occlusion handling)
            min_hits: Minimum detections before track is confirmed
            iou_threshold: Minimum IoU to match detection to existing track
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.tracks = []  # Active tracks
        self.next_id = 0  # Next track ID to assign
        self.frame_count = 0
    
    def update(self, detections):
        """
        Update tracks with new detections.
        
        Args:
            detections: List of [x, y, w, h, confidence] boxes
        
        Returns:
            List of [x, y, w, h, track_id, confidence] for active tracks
        """
        self.frame_count += 1
        
        # Convert detections to [x1, y1, x2, y2, conf] format
        dets = []
        for det in detections:
            x, y, w, h, conf = det
            dets.append([x, y, x + w, y + h, conf])
        dets = np.array(dets) if len(dets) > 0 else np.empty((0, 5))
        
        # Update existing tracks
        matched_indices = []
        unmatched_dets = list(range(len(dets)))
        
        # Match detections to existing tracks
        for track in self.tracks:
            if len(unmatched_dets) == 0:
                break
            
            # Calculate IoU with all unmatched detections
            track_box = track['box']
            ious = [self._iou(track_box, dets[i, :4]) for i in unmatched_dets]
            
            if len(ious) > 0 and max(ious) > self.iou_threshold:
                matched_idx = unmatched_dets[np.argmax(ious)]
                matched_indices.append(matched_idx)
                unmatched_dets.remove(matched_idx)
                
                # Update track with matched detection
                track['box'] = dets[matched_idx, :4]
                track['confidence'] = dets[matched_idx, 4]
                track['age'] = 0
                track['hits'] += 1
        
        # Create new tracks for unmatched detections
        for idx in unmatched_dets:
            new_track = {
                'id': self.next_id,
                'box': dets[idx, :4],
                'confidence': dets[idx, 4],
                'age': 0,
                'hits': 1,
                'start_frame': self.frame_count
            }
            self.tracks.append(new_track)
            self.next_id += 1
        
        # Age tracks and remove old ones
        active_tracks = []
        for track in self.tracks:
            track['age'] += 1
            
            # Keep track if: recently updated OR hits threshold met
            if track['age'] <= self.max_age and track['hits'] >= self.min_hits:
                active_tracks.append(track)
            elif track['age'] <= 1:  # Keep very recent tracks
                active_tracks.append(track)
        
        self.tracks = active_tracks
        
        # Return confirmed tracks in format: [x, y, w, h, track_id, confidence]
        output = []
        for track in self.tracks:
            if track['hits'] >= self.min_hits or track['age'] <= 1:
                x1, y1, x2, y2 = track['box']
                w = x2 - x1
                h = y2 - y1
                output.append([x1, y1, w, h, track['id'], track['confidence']])
        
        return np.array(output) if len(output) > 0 else np.empty((0, 6))
    
    def _iou(self, box1, box2):
        """Calculate Intersection over Union between two boxes."""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Union
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0


# ============================================================================
# CALIBRATION CONSTANTS - ADJUST THESE FOR YOUR SETUP
# ============================================================================

# Camera specifications (Raspberry Pi Camera Module 3)
CAMERA_FOCAL_LENGTH = 3.04  # mm (focal length)
SENSOR_HEIGHT = 2.76  # mm (sensor height)
HORIZONTAL_FOV = 62.2  # degrees (horizontal field of view)

# Distance estimation constants
AVERAGE_PERSON_HEIGHT = 1700  # mm (170 cm - adjust based on your use case)
DISTANCE_CALIBRATION_FACTOR = 1.0  # Multiply distance by this after testing

# Tracking parameters
TRACK_MAX_AGE = 30  # Frames to keep track alive without detection (occlusion handling)
TRACK_MIN_HITS = 3  # Minimum detections before track is confirmed
TRACK_IOU_THRESHOLD = 0.3  # Minimum IoU to match detection to track

# Serial output thresholds (prevents spam from minor movements)
ANGLE_CHANGE_THRESHOLD = 1  # degrees
DISTANCE_CHANGE_THRESHOLD = 30  # mm (5 cm)

# ============================================================================


class Detection:
    def __init__(self, coords, category, conf, metadata):
        """Create a Detection object, recording the bounding box, category and confidence."""
        self.category = category
        self.conf = conf
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)


def parse_detections(metadata: dict):
    """Parse the output tensor into a number of detected objects, scaled to the ISP output."""
    bbox_normalization = intrinsics.bbox_normalization
    threshold = args.threshold
    iou = args.iou
    max_detections = args.max_detections

    np_outputs = imx500.get_outputs(metadata, add_batch=True)
    input_w, input_h = imx500.get_input_size()
    if np_outputs is None:
        return None
    if intrinsics.postprocess == "nanodet":
        boxes, scores, classes = \
            postprocess_nanodet_detection(outputs=np_outputs[0], conf=threshold, iou_thres=iou,
                                          max_out_dets=max_detections)[0]
        from picamera2.devices.imx500.postprocess import scale_boxes
        boxes = scale_boxes(boxes, 1, 1, input_h, input_w, False, False)
    else:
        boxes, scores, classes = np_outputs[0][0], np_outputs[1][0], np_outputs[2][0]
        if bbox_normalization:
            boxes = boxes / input_h

        boxes = np.array_split(boxes, 4, axis=1)
        boxes = zip(*boxes)

    detections = [
        Detection(box, category, score, metadata)
        for box, score, category in zip(boxes, scores, classes)
        if score > threshold
    ]
    return detections


@lru_cache
def get_labels():
    labels = intrinsics.labels

    if intrinsics.ignore_dash_labels:
        labels = [label for label in labels if label and label != "-"]
    return labels


def estimate_distance(bbox_height_pixels, frame_height):
    """
    Estimate distance in mm using assumed person height.
    
    Formula: distance = (real_height × focal_length × image_height) / (object_height_pixels × sensor_height)
    
    Args:
        bbox_height_pixels: Height of bounding box in pixels
        frame_height: Total frame height in pixels
    
    Returns:
        Distance in millimeters
    """
    if bbox_height_pixels < 10:  # avoid division by zero/very small boxes
        return 0
    
    distance_mm = (AVERAGE_PERSON_HEIGHT * CAMERA_FOCAL_LENGTH * frame_height) / \
                  (bbox_height_pixels * SENSOR_HEIGHT)
    
    # Apply calibration factor
    distance_mm *= DISTANCE_CALIBRATION_FACTOR
    
    return int(distance_mm)


def calculate_angle_from_center(cx, frame_width):
    """
    Calculate angle in degrees from center of frame.
    Negative = left of center, Positive = right of center
    
    Args:
        cx: X-coordinate of bounding box center
        frame_width: Total frame width in pixels
    
    Returns:
        Angle in degrees (-31 to +31 for standard Pi camera)
    """
    # Normalize to -0.5 to 0.5 range
    normalized_x = (cx - frame_width / 2) / frame_width
    
    # Convert to angle in degrees
    angle = normalized_x * HORIZONTAL_FOV
    
    return int(angle)


def draw_detections(jobs, camera_config):
    """
    Main tracking and visualization loop.
    Processes detections, maintains tracks, and outputs serial commands.
    
    Args:
        jobs: Queue of (request, async_result) tuples
        camera_config: Camera configuration dict for resolution info
    """
    import serial
    import time

    # ============================================================================
    # SERIAL PORT CONFIGURATION - ADJUST FOR YOUR SYSTEM
    # ============================================================================
    SERIAL_PORT = '/dev/ttyACM0'  # Linux/Pi
    # SERIAL_PORT = 'COM3'  # Windows
    SERIAL_BAUD = 9600
    
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
        time.sleep(2)  # allow port to initialize
        print(f"[INFO] Serial connected on {SERIAL_PORT}")
    except Exception as e:
        print(f"[WARN] Serial not available: {e}")
        ser = None  # fallback to print-only mode
    # ============================================================================

    labels = get_labels()
    
    # Initialize simple tracker
    tracker = SimpleTracker(
        max_age=TRACK_MAX_AGE,
        min_hits=TRACK_MIN_HITS,
        iou_threshold=TRACK_IOU_THRESHOLD
    )
    print("[INFO] Simple IoU tracker initialized")
    
    target_track_id = None  # ID of person we're following
    last_sent = None  # Last sent (angle, distance) to prevent spam
    frame_count = 0
    
    # Fallback detection list
    last_detections = []
    
    # Get configured frame dimensions
    default_width = camera_config.get('main', {}).get('size', (1920, 1080))[0]
    default_height = camera_config.get('main', {}).get('size', (1920, 1080))[1]
    print(f"[INFO] Using frame size: {default_width}x{default_height}")

    target_track_id = None  # ID of person we're following
    last_sent = None  # Last sent (angle, distance) to prevent spam
    frame_count = 0
    
    # --- ADD THESE TWO NEW VARIABLES ---
    last_target_box = None 
    target_is_lost = False
    
    # --- ADD THESE FOR THE GRACE PERIOD ---
    frames_target_lost = 0     # Counter for consecutive lost frames
    MAX_LOST_FRAMES = 25       # How many frames to wait before stopping (tune this!)

    while (job := jobs.get()) is not None:
        request, async_result = job
        detections = async_result.get()
        frame_count += 1
        
        if detections is None:
            detections = last_detections
        else:
            last_detections = detections
        
        # Get frame dimensions - use configured output size, not sensor crop
        # ScalerCrop gives sensor dimensions which can be much larger than output
        frame_width = default_width
        frame_height = default_height
        
        # Filter to only person detections (class 0 in COCO)
        person_detections = [d for d in detections if int(d.category) == 0]
        
        if len(person_detections) > 0:
            # Convert detections to tracker format: [x, y, w, h, confidence]
            dets = []
            for d in person_detections:
                x, y, w, h = d.box
                dets.append([x, y, w, h, d.conf])
            
            # Update tracker - returns [x, y, w, h, track_id, confidence]
            tracks = tracker.update(dets)
            
            # ================================================================
            # TARGET SELECTION & RE-ACQUISITION LOGIC
            # ================================================================
            target_found = False
            target_track_data = None
            
            # 1. Try to find our existing target in the current tracks
            for track in tracks:
                if target_track_id is not None and int(track[4]) == target_track_id:
                    target_found = True
                    target_track_data = track
                    break
                    
            # 2. If target is lost, try to re-find it based on last known position
            if not target_found and target_track_id is not None and last_target_box is not None:
                best_iou = 0
                best_id = None
                
                for track in tracks:
                    x, y, w, h, t_id, _ = track
                    t_box = [x, y, x+w, y+h]
                    iou = tracker._iou(last_target_box, t_box)
                    
                    # If this new track overlaps where the target just was (adjust 0.15 if needed)
                    if iou > 0.15 and iou > best_iou: 
                        best_iou = iou
                        best_id = int(t_id)
                
                if best_id is not None:
                    print(f"[INFO] Target re-acquired! Old ID: {target_track_id}, New ID: {best_id}")
                    target_track_id = best_id
                    target_found = True
                    # Grab the track data for the re-found target
                    for track in tracks:
                        if int(track[4]) == target_track_id:
                            target_track_data = track
                            break

            # 3. If STILL no target, but we used to have one, STOP THE ROBOT
            if not target_found and target_track_id is not None:
                frames_target_lost += 1  # Increment our missing frame counter
                
                # Only trigger the safety stop if they've been gone too long
                if frames_target_lost > MAX_LOST_FRAMES:
                    if not target_is_lost:
                        print(f"[WARN] Target lost for {frames_target_lost} frames! Stopping robot.")
                        # Use your existing Manual command format to force a stop
                        stop_msg = "M R90 L90\n"
                        if ser:
                            ser.write(stop_msg.encode('utf-8'))
                        print(stop_msg.strip())
                        target_is_lost = True  # Prevent spamming the serial port
                
                # We purposefully DO NOT set target_track_id = None. 
                # This prevents it from locking onto another person in the frame.
                pass

            # 4. Initial target lock (only happens at the very start)
            if target_track_id is None and len(tracks) > 0:
                max_area = 0
                for track in tracks:
                    x, y, w, h, track_id, conf = track
                    area = w * h
                    if area > max_area:
                        max_area = area
                        target_track_id = int(track_id)
                        target_track_data = track
                print(f"[INFO] Initial Target locked: ID {target_track_id}")
                target_found = True

            # 5. Process target track and send serial command
            if target_found and target_track_data is not None:
                target_is_lost = False # Reset lost flag
                frames_target_lost = 0 # <--- ADD THIS: Reset the grace period counter!
                
                x, y, w, h, track_id, conf = target_track_data
                
                # Save last known position for future re-acquisition
                last_target_box = [x, y, x+w, y+h]
                
                # Calculate center, angle, and distance
                cx = int(x + w / 2)
                cy = int(y + h / 2)
                
                angle = calculate_angle_from_center(cx, frame_width)
                distance = estimate_distance(h, frame_height)
                
                current = (angle, distance)
                
                # Send if changed significantly
                if last_sent is None or \
                   abs(current[0] - last_sent[0]) > ANGLE_CHANGE_THRESHOLD or \
                   abs(current[1] - last_sent[1]) > DISTANCE_CHANGE_THRESHOLD:
                    
                    msg = f"A T{angle:+03d} D{distance:04d}\n"
                    
                    if ser:
                        ser.write(msg.encode('utf-8'))
                    print(f"{msg.strip()}") 
                    
                    last_sent = current
                    
                    
                    
                    
            # ================================================================
            # VISUALIZATION - Draw all tracks
            # ================================================================
            with MappedArray(request, 'main') as m:
                for track in tracks:
                    x, y, w, h, track_id, conf = track
                    track_id = int(track_id)
                    
                    # Highlight target in red, others in green
                    color = (0, 0, 255) if track_id == target_track_id else (0, 255, 0)
                    thickness = 3 if track_id == target_track_id else 2
                    
                    # Draw bounding box
                    cv2.rectangle(m.array, (int(x), int(y)), (int(x + w), int(y + h)), 
                                color, thickness)
                    
                    # Draw label
                    label = f"ID:{track_id}"
                    if track_id == target_track_id:
                        label += " [TARGET]"
                    
                    cv2.putText(m.array, label, (int(x), int(y)-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Draw center point for target
                    if track_id == target_track_id:
                        cx = int(x + w / 2)
                        cy = int(y + h / 2)
                        cv2.circle(m.array, (cx, cy), 5, (0, 0, 255), -1)
                
                # Draw frame counter and target info
                info_text = f"Frame: {frame_count} | Tracks: {len(tracks)}"
                if target_track_id:
                    info_text += f" | Target: ID{target_track_id}"
                cv2.putText(m.array, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if intrinsics.preserve_aspect_ratio:
                    b_x, b_y, b_w, b_h = imx500.get_roi_scaled(request)
                    cv2.putText(m.array, "ROI", (b_x + 5, b_y + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    cv2.rectangle(m.array, (b_x, b_y), (b_x + b_w, b_y + b_h), (255, 0, 0, 0))
                
                # cv2.imshow('IMX500 Tracking', m.array)
                # cv2.waitKey(1)
        else:
            # No person detections this frame
            with MappedArray(request, 'main') as m:
                cv2.putText(m.array, "No person detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                # cv2.imshow('IMX500 Tracking', m.array)
                # cv2.waitKey(1)
        
        request.release()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="Path of the model",
                        default="/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk")
    parser.add_argument("--fps", type=int, help="Frames per second")
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction, help="Normalize bbox")
    parser.add_argument("--threshold", type=float, default=0.55, help="Detection threshold")
    parser.add_argument("--iou", type=float, default=0.65, help="Set iou threshold")
    parser.add_argument("--max-detections", type=int, default=10, help="Set max detections")
    parser.add_argument("--ignore-dash-labels", action=argparse.BooleanOptionalAction, help="Remove '-' labels ")
    parser.add_argument("--postprocess", choices=["", "nanodet"],
                        default=None, help="Run post process of type")
    parser.add_argument("-r", "--preserve-aspect-ratio", action=argparse.BooleanOptionalAction,
                        help="preserve the pixel aspect ratio of the input tensor")
    parser.add_argument("--labels", type=str,
                        help="Path to the labels file")
    parser.add_argument("--print-intrinsics", action="store_true",
                        help="Print JSON network_intrinsics then exit")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    # This must be called before instantiation of Picamera2
    imx500 = IMX500(args.model)
    intrinsics = imx500.network_intrinsics
    if not intrinsics:
        intrinsics = NetworkIntrinsics()
        intrinsics.task = "object detection"
    elif intrinsics.task != "object detection":
        print("Network is not an object detection task", file=sys.stderr)
        exit()

    # Override intrinsics from args
    for key, value in vars(args).items():
        if key == 'labels' and value is not None:
            with open(value, 'r') as f:
                intrinsics.labels = f.read().splitlines()
        elif hasattr(intrinsics, key) and value is not None:
            setattr(intrinsics, key, value)

    # Defaults
    if intrinsics.labels is None:
        with open("assets/coco_labels.txt", "r") as f:
            intrinsics.labels = f.read().splitlines()
    intrinsics.update_with_defaults()

    if args.print_intrinsics:
        print(intrinsics)
        exit()

    picam2 = Picamera2(imx500.camera_num)
    main = {'format': 'RGB888'}
    config = picam2.create_preview_configuration(main, controls={"FrameRate": intrinsics.inference_rate}, buffer_count=12)

    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=False)
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()

    pool = multiprocessing.Pool(processes=2)
    jobs = queue.Queue()

    thread = threading.Thread(target=draw_detections, args=(jobs, config))
    thread.start()

    print("[INFO] Starting tracking loop...")
    print("[INFO] Using simple IoU-based tracker (no external dependencies)")
    print(f"[INFO] Serial output format: A T±XX D#### (Angle in degrees, Distance in mm)")

    try:
        while True:
            request = picam2.capture_request()
            metadata = request.get_metadata()
            if metadata:
                async_result = pool.apply_async(parse_detections, (metadata,))
                jobs.put((request, async_result))
            else:
                request.release()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
        jobs.put(None)
        thread.join()
        picam2.stop()
        pool.close()
        pool.join()
        print("[INFO] Cleanup complete")
