import argparse
import atexit
import multiprocessing
import queue
import sys
import threading
import time
from functools import lru_cache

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

# Motor / PWM configuration
DEFAULT_LEFT_PWM_PIN = 12  # BCM numbering, adjust to match your Pi wiring
DEFAULT_RIGHT_PWM_PIN = 13  # BCM numbering, adjust to match your Pi wiring
DEFAULT_LEFT_LED_PIN = None
DEFAULT_RIGHT_LED_PIN = None

SERVO_NEUTRAL_ANGLE = 90
SERVO_MIN_PULSE_US = 544  # Arduino Servo.write(0)
SERVO_MAX_PULSE_US = 2400  # Arduino Servo.write(180)
SERVO_FREQUENCY_HZ = 50

MANUAL_POWER_RANGE = 50
AUTO_POWER_RANGE = 60
MAX_ALLOWED_POWER_CHANGE = 50
TARGET_ANGLE = 0
TARGET_DISTANCE = 2200
DISTANCE_DEADZONE_MM = 200
SPEED_FEEDFORWARD = 3
CONTROL_TIMEOUT_SECONDS = 0.2
MAX_LOST_FRAMES = 25

# PID parameters ported from the Arduino controller
ANGLE_KP = 1.25
ANGLE_KI = 0.0
ANGLE_KD = 0.25

HIGH_SPEED_ANGLE_KP = 0.4
HIGH_SPEED_ANGLE_KI = 0.0
HIGH_SPEED_ANGLE_KD = 0.1

TRANSITION_SPEED_LOW = 6.0
TRANSITION_SPEED_HIGH = 40.0

DISTANCE_KP = 0.03
DISTANCE_KI = 0.0
DISTANCE_KD = 0.0015

ANGLE_INTEGRAL_LIMIT = 500.0
DISTANCE_INTEGRAL_LIMIT = 1000.0

# Console logging thresholds (prevents spam from minor movements)
ANGLE_CHANGE_THRESHOLD = 1  # degrees
DISTANCE_CHANGE_THRESHOLD = 30  # mm (5 cm)

# ============================================================================


def constrain(value, minimum, maximum):
    """Clamp value between minimum and maximum."""
    return max(minimum, min(maximum, value))


class ServoPWMBackend:
    """
    Servo-style PWM output for Raspberry Pi.

    Prefers pigpio for stable timing, falls back to RPi.GPIO, and finally to a
    mock backend so the script can still be developed off-device.
    """

    def __init__(self, preferred_backend="auto"):
        self.preferred_backend = preferred_backend
        self.backend_name = "mock"
        self._pigpio = None
        self._pi = None
        self._gpio = None
        self._pwms = {}
        self._servo_pins = set()
        self._digital_pins = set()
        self._initialize_backend()

    def _initialize_backend(self):
        errors = []

        if self.preferred_backend in ("auto", "pigpio"):
            try:
                import pigpio

                pi = pigpio.pi()
                if not pi.connected:
                    raise RuntimeError("pigpio daemon is not reachable")

                self._pigpio = pigpio
                self._pi = pi
                self.backend_name = "pigpio"
                return
            except Exception as exc:
                errors.append(f"pigpio: {exc}")
                if self.preferred_backend == "pigpio":
                    raise

        if self.preferred_backend in ("auto", "rpi-gpio"):
            try:
                import RPi.GPIO as GPIO

                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                self._gpio = GPIO
                self.backend_name = "rpi-gpio"
                return
            except Exception as exc:
                errors.append(f"RPi.GPIO: {exc}")
                if self.preferred_backend == "rpi-gpio":
                    raise

        if errors:
            print(f"[WARN] PWM backend unavailable ({'; '.join(errors)}). Running in mock mode.")

    def setup_servo(self, pin, initial_angle=SERVO_NEUTRAL_ANGLE):
        """Initialize a servo-style PWM pin."""
        if pin is None:
            return

        self._servo_pins.add(pin)

        if self.backend_name == "pigpio":
            self._pi.set_mode(pin, self._pigpio.OUTPUT)
            self.write_servo(pin, initial_angle)
            return

        if self.backend_name == "rpi-gpio":
            self._gpio.setup(pin, self._gpio.OUT)
            pwm = self._gpio.PWM(pin, SERVO_FREQUENCY_HZ)
            pwm.start(self._angle_to_duty_cycle(initial_angle))
            self._pwms[pin] = pwm

    def write_servo(self, pin, angle):
        """Write a Servo.write-style angle (0-180)."""
        if pin is None:
            return

        angle = int(round(constrain(angle, 0, 180)))

        if self.backend_name == "pigpio":
            pulsewidth = self._angle_to_pulsewidth(angle)
            self._pi.set_servo_pulsewidth(pin, pulsewidth)
            return

        if self.backend_name == "rpi-gpio":
            pwm = self._pwms.get(pin)
            if pwm is None:
                self.setup_servo(pin, angle)
                return
            pwm.ChangeDutyCycle(self._angle_to_duty_cycle(angle))

    def setup_digital(self, pin):
        """Initialize an optional digital output pin."""
        if pin is None:
            return

        self._digital_pins.add(pin)

        if self.backend_name == "pigpio":
            self._pi.set_mode(pin, self._pigpio.OUTPUT)
            self._pi.write(pin, 0)
            return

        if self.backend_name == "rpi-gpio":
            self._gpio.setup(pin, self._gpio.OUT)
            self._gpio.output(pin, self._gpio.LOW)

    def write_digital(self, pin, is_high):
        """Write a digital output if one is configured."""
        if pin is None:
            return

        if self.backend_name == "pigpio":
            self._pi.write(pin, 1 if is_high else 0)
            return

        if self.backend_name == "rpi-gpio":
            self._gpio.output(pin, self._gpio.HIGH if is_high else self._gpio.LOW)

    def cleanup(self):
        """Release GPIO resources."""
        if self.backend_name == "pigpio" and self._pi is not None:
            for pin in self._servo_pins:
                self._pi.set_servo_pulsewidth(pin, 0)
            for pin in self._digital_pins:
                self._pi.write(pin, 0)
            self._pi.stop()
            return

        if self.backend_name == "rpi-gpio" and self._gpio is not None:
            for pwm in self._pwms.values():
                pwm.stop()
            self._gpio.cleanup()

    @staticmethod
    def _angle_to_pulsewidth(angle):
        span = SERVO_MAX_PULSE_US - SERVO_MIN_PULSE_US
        return int(round(SERVO_MIN_PULSE_US + (span * angle / 180.0)))

    @classmethod
    def _angle_to_duty_cycle(cls, angle):
        pulsewidth = cls._angle_to_pulsewidth(angle)
        return (pulsewidth / 20000.0) * 100.0


class RoboPackMotorController:
    """Direct Pi motor controller that mirrors the Arduino PID behavior."""

    def __init__(
        self,
        left_pwm_pin,
        right_pwm_pin,
        left_led_pin=None,
        right_led_pin=None,
        preferred_backend="auto",
        enabled=True,
    ):
        self.enabled = enabled
        self.left_pwm_pin = left_pwm_pin
        self.right_pwm_pin = right_pwm_pin
        self.left_led_pin = left_led_pin
        self.right_led_pin = right_led_pin
        self.backend = ServoPWMBackend(preferred_backend if enabled else "mock")

        self._lock = threading.Lock()
        self._shutdown = False
        self._timed_out = False

        self.last_left_output = SERVO_NEUTRAL_ANGLE
        self.last_right_output = SERVO_NEUTRAL_ANGLE
        self.last_command_time = time.monotonic()

        self.angle_integral = 0.0
        self.angle_last_error = 0.0
        self.angle_last_time = self.last_command_time

        self.distance_integral = 0.0
        self.distance_last_error = 0.0
        self.distance_last_time = self.last_command_time

        if self.enabled:
            self.backend.setup_servo(self.left_pwm_pin, SERVO_NEUTRAL_ANGLE)
            self.backend.setup_servo(self.right_pwm_pin, SERVO_NEUTRAL_ANGLE)
            self.backend.setup_digital(self.left_led_pin)
            self.backend.setup_digital(self.right_led_pin)
            self._set_activity_leds_locked(self.last_left_output, self.last_right_output)
            print(f"[INFO] Motor PWM backend: {self.backend.backend_name}")
            print(
                f"[INFO] Left PWM GPIO {self.left_pwm_pin}, "
                f"Right PWM GPIO {self.right_pwm_pin}"
            )
        else:
            print("[INFO] Motor output disabled; running detection only.")

        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    def apply_manual_power(self, left_power, right_power):
        """Apply manual motor power using the original Arduino limits."""
        with self._lock:
            self._timed_out = False
            left_power = constrain(
                int(round(left_power)),
                SERVO_NEUTRAL_ANGLE - MANUAL_POWER_RANGE,
                SERVO_NEUTRAL_ANGLE + MANUAL_POWER_RANGE,
            )
            right_power = constrain(
                int(round(right_power)),
                SERVO_NEUTRAL_ANGLE - MANUAL_POWER_RANGE,
                SERVO_NEUTRAL_ANGLE + MANUAL_POWER_RANGE,
            )
            self._reset_pid_locked()
            applied = self._apply_motor_power_locked(left_power, right_power)
            self.last_command_time = time.monotonic()
            return applied

    def update_auto_target(self, detected_angle, detected_distance):
        """Run the ported PID controller and update the motor outputs."""
        with self._lock:
            self._timed_out = False
            current_time = time.monotonic()
            dt = current_time - self.angle_last_time

            angle_error = detected_angle - TARGET_ANGLE
            distance_error = detected_distance - TARGET_DISTANCE

            if abs(distance_error) <= DISTANCE_DEADZONE_MM:
                distance_error = 0

            if dt <= 0:
                self.last_command_time = current_time
                return self.last_left_output, self.last_right_output

            distance_p = distance_error * DISTANCE_KP
            self.distance_integral += distance_error * dt
            self.distance_integral = constrain(
                self.distance_integral, -DISTANCE_INTEGRAL_LIMIT, DISTANCE_INTEGRAL_LIMIT
            )
            distance_i = self.distance_integral * DISTANCE_KI
            distance_derivative = (distance_error - self.distance_last_error) / dt
            distance_d = distance_derivative * DISTANCE_KD
            speed_correction = distance_p + distance_i + distance_d

            if speed_correction > 0:
                speed_correction += SPEED_FEEDFORWARD
            elif speed_correction < 0:
                speed_correction -= SPEED_FEEDFORWARD

            self.distance_last_error = distance_error
            self.distance_last_time = current_time
            speed_correction = constrain(speed_correction, -40, 40)

            current_speed = abs(speed_correction)
            interpolation = (current_speed - TRANSITION_SPEED_LOW) / (
                TRANSITION_SPEED_HIGH - TRANSITION_SPEED_LOW
            )
            interpolation = constrain(interpolation, 0.0, 1.0)

            current_angle_kp = ANGLE_KP + interpolation * (HIGH_SPEED_ANGLE_KP - ANGLE_KP)
            current_angle_ki = ANGLE_KI + interpolation * (HIGH_SPEED_ANGLE_KI - ANGLE_KI)
            current_angle_kd = ANGLE_KD + interpolation * (HIGH_SPEED_ANGLE_KD - ANGLE_KD)

            angle_p = angle_error * current_angle_kp
            self.angle_integral += angle_error * dt
            self.angle_integral = constrain(
                self.angle_integral, -ANGLE_INTEGRAL_LIMIT, ANGLE_INTEGRAL_LIMIT
            )
            angle_i = self.angle_integral * current_angle_ki
            angle_derivative = (angle_error - self.angle_last_error) / dt
            angle_d = angle_derivative * current_angle_kd
            turn_correction = constrain(angle_p + angle_i + angle_d, -30, 30)

            self.angle_last_error = angle_error
            self.angle_last_time = current_time

            left_power = SERVO_NEUTRAL_ANGLE + speed_correction + turn_correction
            right_power = SERVO_NEUTRAL_ANGLE + speed_correction - turn_correction

            left_power = constrain(
                int(round(left_power)),
                SERVO_NEUTRAL_ANGLE - AUTO_POWER_RANGE,
                SERVO_NEUTRAL_ANGLE + AUTO_POWER_RANGE,
            )
            right_power = constrain(
                int(round(right_power)),
                SERVO_NEUTRAL_ANGLE - AUTO_POWER_RANGE,
                SERVO_NEUTRAL_ANGLE + AUTO_POWER_RANGE,
            )

            applied = self._apply_motor_power_locked(left_power, right_power)
            self.last_command_time = current_time
            return applied

    def stop(self, reset_pid=True):
        """Stop both motors."""
        with self._lock:
            self._timed_out = False
            applied = self._apply_motor_power_locked(SERVO_NEUTRAL_ANGLE, SERVO_NEUTRAL_ANGLE)
            if reset_pid:
                self._reset_pid_locked()
            self.last_command_time = time.monotonic()
            return applied

    def close(self):
        """Stop the motors and release GPIO resources."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True

        self.stop(reset_pid=True)
        time.sleep(0.1)
        self._watchdog_thread.join(timeout=0.5)
        self.backend.cleanup()

    def _watchdog_loop(self):
        while True:
            time.sleep(0.05)
            with self._lock:
                if self._shutdown:
                    return

                elapsed = time.monotonic() - self.last_command_time
                motors_active = (
                    self.last_left_output != SERVO_NEUTRAL_ANGLE
                    or self.last_right_output != SERVO_NEUTRAL_ANGLE
                )

                if elapsed > CONTROL_TIMEOUT_SECONDS and motors_active:
                    if not self._timed_out:
                        print(
                            f"[WARN] No motor update for {CONTROL_TIMEOUT_SECONDS:.2f}s. "
                            "Stopping motors."
                        )
                        self._timed_out = True
                    self._apply_motor_power_locked(SERVO_NEUTRAL_ANGLE, SERVO_NEUTRAL_ANGLE)
                    self._reset_pid_locked()

    def _apply_motor_power_locked(self, left_power, right_power):
        left_output = int(constrain(left_power, 0, 180))
        right_output = int(constrain(180 - right_power, 0, 180))

        if abs(left_output - self.last_left_output) > MAX_ALLOWED_POWER_CHANGE:
            left_output = SERVO_NEUTRAL_ANGLE
            right_output = SERVO_NEUTRAL_ANGLE
        if abs(right_output - self.last_right_output) > MAX_ALLOWED_POWER_CHANGE:
            left_output = SERVO_NEUTRAL_ANGLE
            right_output = SERVO_NEUTRAL_ANGLE

        if self.enabled:
            self.backend.write_servo(self.left_pwm_pin, left_output)
            self.backend.write_servo(self.right_pwm_pin, right_output)

        self.last_left_output = left_output
        self.last_right_output = right_output
        self._set_activity_leds_locked(left_output, right_output)
        return left_output, right_output

    def _reset_pid_locked(self):
        now = time.monotonic()
        self.angle_integral = 0.0
        self.angle_last_error = 0.0
        self.angle_last_time = now
        self.distance_integral = 0.0
        self.distance_last_error = 0.0
        self.distance_last_time = now

    def _set_activity_leds_locked(self, left_output, right_output):
        if not self.enabled:
            return

        self.backend.write_digital(self.left_led_pin, left_output != SERVO_NEUTRAL_ANGLE)
        self.backend.write_digital(self.right_led_pin, right_output != SERVO_NEUTRAL_ANGLE)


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


def draw_detections(jobs, camera_config, runtime_args):
    """
    Main tracking and visualization loop.
    Processes detections, maintains tracks, and drives the Pi PWM outputs directly.

    Args:
        jobs: Queue of (request, async_result) tuples
        camera_config: Camera configuration dict for resolution info
        runtime_args: Parsed CLI args for GPIO configuration
    """
    motor_controller = RoboPackMotorController(
        left_pwm_pin=runtime_args.left_pwm_pin,
        right_pwm_pin=runtime_args.right_pwm_pin,
        left_led_pin=runtime_args.left_led_pin,
        right_led_pin=runtime_args.right_led_pin,
        preferred_backend=runtime_args.motor_backend,
        enabled=not runtime_args.no_motors,
    )
    atexit.register(motor_controller.close)

    tracker = SimpleTracker(
        max_age=TRACK_MAX_AGE,
        min_hits=TRACK_MIN_HITS,
        iou_threshold=TRACK_IOU_THRESHOLD,
    )
    print("[INFO] Simple IoU tracker initialized")

    target_track_id = None
    last_reported_target = None
    frame_count = 0
    last_detections = []
    last_target_box = None
    target_is_lost = False
    frames_target_lost = 0

    default_width = camera_config.get("main", {}).get("size", (1920, 1080))[0]
    default_height = camera_config.get("main", {}).get("size", (1920, 1080))[1]
    print(f"[INFO] Using frame size: {default_width}x{default_height}")

    def mark_target_missing():
        nonlocal frames_target_lost, target_is_lost

        if target_track_id is None:
            return

        frames_target_lost += 1
        if frames_target_lost > MAX_LOST_FRAMES and not target_is_lost:
            print(f"[WARN] Target lost for {frames_target_lost} frames. Stopping robot.")
            motor_controller.stop(reset_pid=True)
            target_is_lost = True

    try:
        while (job := jobs.get()) is not None:
            request, async_result = job
            try:
                detections = async_result.get()
                frame_count += 1

                if detections is None:
                    detections = last_detections
                else:
                    last_detections = detections

                frame_width = default_width
                frame_height = default_height
                tracks = np.empty((0, 6))
                status_text = None
                target_found = False
                target_track_data = None

                person_detections = [d for d in detections if int(d.category) == 0]

                if person_detections:
                    dets = []
                    for detection in person_detections:
                        x, y, w, h = detection.box
                        dets.append([x, y, w, h, detection.conf])

                    tracks = tracker.update(dets)

                    for track in tracks:
                        if target_track_id is not None and int(track[4]) == target_track_id:
                            target_found = True
                            target_track_data = track
                            break

                    if not target_found and target_track_id is not None and last_target_box is not None:
                        best_iou = 0.0
                        best_id = None

                        for track in tracks:
                            x, y, w, h, track_id, _ = track
                            track_box = [x, y, x + w, y + h]
                            iou = tracker._iou(last_target_box, track_box)

                            if iou > 0.15 and iou > best_iou:
                                best_iou = iou
                                best_id = int(track_id)

                        if best_id is not None:
                            print(
                                f"[INFO] Target re-acquired! Old ID: {target_track_id}, "
                                f"New ID: {best_id}"
                            )
                            target_track_id = best_id
                            target_found = True
                            for track in tracks:
                                if int(track[4]) == target_track_id:
                                    target_track_data = track
                                    break

                    if target_track_id is None and len(tracks) > 0:
                        max_area = 0
                        for track in tracks:
                            x, y, w, h, track_id, _ = track
                            area = w * h
                            if area > max_area:
                                max_area = area
                                target_track_id = int(track_id)
                                target_track_data = track
                        print(f"[INFO] Initial target locked: ID {target_track_id}")
                        target_found = target_track_data is not None

                    if target_found and target_track_data is not None:
                        target_is_lost = False
                        frames_target_lost = 0

                        x, y, w, h, track_id, conf = target_track_data
                        last_target_box = [x, y, x + w, y + h]

                        cx = int(x + w / 2)
                        cy = int(y + h / 2)
                        angle = calculate_angle_from_center(cx, frame_width)
                        distance = estimate_distance(h, frame_height)

                        motor_controller.update_auto_target(angle, distance)

                        current_target = (angle, distance)
                        if (
                            last_reported_target is None
                            or abs(current_target[0] - last_reported_target[0]) > ANGLE_CHANGE_THRESHOLD
                            or abs(current_target[1] - last_reported_target[1]) > DISTANCE_CHANGE_THRESHOLD
                        ):
                            print(f"[INFO] Target command | angle={angle:+03d} | distance={distance:04d}mm")
                            last_reported_target = current_target
                    else:
                        mark_target_missing()
                        if target_track_id is not None:
                            status_text = f"Target missing: {frames_target_lost}/{MAX_LOST_FRAMES}"
                else:
                    mark_target_missing()
                    status_text = "No person detected"

                with MappedArray(request, "main") as mapped:
                    for track in tracks:
                        x, y, w, h, track_id, conf = track
                        track_id = int(track_id)

                        color = (0, 0, 255) if track_id == target_track_id else (0, 255, 0)
                        thickness = 3 if track_id == target_track_id else 2

                        cv2.rectangle(
                            mapped.array,
                            (int(x), int(y)),
                            (int(x + w), int(y + h)),
                            color,
                            thickness,
                        )

                        label = f"ID:{track_id}"
                        if track_id == target_track_id:
                            label += " [TARGET]"

                        cv2.putText(
                            mapped.array,
                            label,
                            (int(x), int(y) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2,
                        )

                        if track_id == target_track_id:
                            cx = int(x + w / 2)
                            cy = int(y + h / 2)
                            cv2.circle(mapped.array, (cx, cy), 5, (0, 0, 255), -1)

                    info_text = f"Frame: {frame_count} | Tracks: {len(tracks)}"
                    if target_track_id is not None:
                        info_text += f" | Target: ID{target_track_id}"

                    cv2.putText(
                        mapped.array,
                        info_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    if status_text:
                        cv2.putText(
                            mapped.array,
                            status_text,
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )

                    if intrinsics.preserve_aspect_ratio:
                        b_x, b_y, b_w, b_h = imx500.get_roi_scaled(request)
                        cv2.putText(
                            mapped.array,
                            "ROI",
                            (b_x + 5, b_y + 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 0, 0),
                            1,
                        )
                        cv2.rectangle(
                            mapped.array,
                            (b_x, b_y),
                            (b_x + b_w, b_y + b_h),
                            (255, 0, 0, 0),
                        )
            finally:
                request.release()
    finally:
        motor_controller.close()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        help="Path of the model",
        default="/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk",
    )
    parser.add_argument("--fps", type=int, help="Frames per second")
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction, help="Normalize bbox")
    parser.add_argument("--threshold", type=float, default=0.55, help="Detection threshold")
    parser.add_argument("--iou", type=float, default=0.65, help="Set iou threshold")
    parser.add_argument("--max-detections", type=int, default=10, help="Set max detections")
    parser.add_argument("--ignore-dash-labels", action=argparse.BooleanOptionalAction, help="Remove '-' labels ")
    parser.add_argument("--postprocess", choices=["", "nanodet"], default=None, help="Run post process of type")
    parser.add_argument(
        "-r",
        "--preserve-aspect-ratio",
        action=argparse.BooleanOptionalAction,
        help="preserve the pixel aspect ratio of the input tensor",
    )
    parser.add_argument("--labels", type=str, help="Path to the labels file")
    parser.add_argument("--print-intrinsics", action="store_true", help="Print JSON network_intrinsics then exit")
    parser.add_argument("--left-pwm-pin", type=int, default=DEFAULT_LEFT_PWM_PIN,
                        help="BCM GPIO pin for the left motor PWM signal")
    parser.add_argument("--right-pwm-pin", type=int, default=DEFAULT_RIGHT_PWM_PIN,
                        help="BCM GPIO pin for the right motor PWM signal")
    parser.add_argument("--left-led-pin", type=int, default=DEFAULT_LEFT_LED_PIN,
                        help="Optional BCM GPIO pin for the left motor activity LED")
    parser.add_argument("--right-led-pin", type=int, default=DEFAULT_RIGHT_LED_PIN,
                        help="Optional BCM GPIO pin for the right motor activity LED")
    parser.add_argument("--motor-backend", choices=["auto", "pigpio", "rpi-gpio"], default="auto",
                        help="PWM backend to use on the Raspberry Pi")
    parser.add_argument("--no-motors", action="store_true",
                        help="Disable motor PWM output and run vision only")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    pool = None
    thread = None
    picam2 = None
    jobs = queue.Queue()

    try:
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
            if key == "labels" and value is not None:
                with open(value, "r") as file_obj:
                    intrinsics.labels = file_obj.read().splitlines()
            elif hasattr(intrinsics, key) and value is not None:
                setattr(intrinsics, key, value)

        # Defaults
        if intrinsics.labels is None:
            try:
                with open("assets/coco_labels.txt", "r") as file_obj:
                    intrinsics.labels = file_obj.read().splitlines()
            except FileNotFoundError:
                intrinsics.labels = ["person"]
                print("[WARN] assets/coco_labels.txt not found. Using a minimal label fallback.")
        intrinsics.update_with_defaults()

        if args.print_intrinsics:
            print(intrinsics)
            exit()

        picam2 = Picamera2(imx500.camera_num)
        main = {"format": "RGB888"}
        config = picam2.create_preview_configuration(
            main,
            controls={"FrameRate": intrinsics.inference_rate},
            buffer_count=12,
        )

        imx500.show_network_fw_progress_bar()
        picam2.start(config, show_preview=False)
        if intrinsics.preserve_aspect_ratio:
            imx500.set_auto_aspect_ratio()

        pool = multiprocessing.Pool(processes=2)
        thread = threading.Thread(target=draw_detections, args=(jobs, config, args), daemon=True)
        thread.start()

        print("[INFO] Starting tracking loop...")
        print("[INFO] Using simple IoU-based tracker (no external dependencies)")
        if args.no_motors:
            print("[INFO] Motor output disabled (--no-motors)")
        else:
            print("[INFO] Direct Pi PWM motor control enabled")
            print(
                f"[INFO] PWM pins | left GPIO {args.left_pwm_pin} | "
                f"right GPIO {args.right_pwm_pin}"
            )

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
    finally:
        jobs.put(None)
        if thread is not None:
            thread.join(timeout=3.0)
        if picam2 is not None:
            picam2.stop()
        if pool is not None:
            pool.close()
            pool.join()
        print("[INFO] Cleanup complete")
