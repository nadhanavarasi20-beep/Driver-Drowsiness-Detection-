import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

class DrowsinessDetector:
    def __init__(self, ear_threshold=0.22, consecutive_frames=12, mar_threshold=0.6):
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.mar_threshold = mar_threshold
        
        # Landmark indices for MediaPipe Face Landmarker (468/478 landmarks)
        # Left Eye landmark indices
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380] # [p1, p2, p3, p4, p5, p6]
        # Right Eye landmark indices
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144] # [p1, p2, p3, p4, p5, p6]
        # Mouth landmark indices for Yawn detection
        self.MOUTH = [61, 81, 13, 311, 402, 14] # [left, top_outer, top_inner, right, bottom_inner, bottom_outer]
        
        # Store model path & options for lazy initialization
        self.model_path = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
        if not os.path.exists(self.model_path):
            print("Downloading face_landmarker.task model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, self.model_path)
            print("Download completed.")

        self._landmarker = None

        # State counters
        self.closed_eye_counter = 0
        self.total_blinks = 0
        self.eye_was_closed = False
        self.is_drowsy = False
        self.is_yawning = False
        self.yawn_counter = 0
        self.status = "Normal"

    @property
    def landmarker(self):
        if self._landmarker is None:
            base_options = python.BaseOptions(model_asset_path=self.model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def _euclidean_dist(self, pt1, pt2):
        return np.linalg.norm(np.array(pt1) - np.array(pt2))

    def calculate_ear(self, landmarks, eye_indices, img_w, img_h):
        # Extract (x, y) coordinates for landmarks
        coords = []
        for idx in eye_indices:
            lm = landmarks[idx]
            coords.append((lm.x * img_w, lm.y * img_h))
        
        # Vertical distances
        v1 = self._euclidean_dist(coords[1], coords[5])
        v2 = self._euclidean_dist(coords[2], coords[4])
        # Horizontal distance
        h = self._euclidean_dist(coords[0], coords[3])
        
        if h == 0:
            return 0.0
            
        ear = (v1 + v2) / (2.0 * h)
        return ear

    def calculate_mar(self, landmarks, mouth_indices, img_w, img_h):
        coords = []
        for idx in mouth_indices:
            lm = landmarks[idx]
            coords.append((lm.x * img_w, lm.y * img_h))
            
        # Vertical distance between inner lips
        v = self._euclidean_dist(coords[2], coords[4])
        # Horizontal distance between mouth corners
        h = self._euclidean_dist(coords[0], coords[3])
        
        if h == 0:
            return 0.0
            
        mar = v / h
        return mar

    def process_frame(self, frame_np):
        """
        Processes an RGB image frame numpy array and returns analysis metrics.
        """
        img_h, img_w, _ = frame_np.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_np)
        results = self.landmarker.detect(mp_image)
        
        metrics = {
            "face_detected": False,
            "ear": 0.0,
            "left_ear": 0.0,
            "right_ear": 0.0,
            "mar": 0.0,
            "is_drowsy": False,
            "is_yawning": False,
            "closed_eye_counter": self.closed_eye_counter,
            "blinks": self.total_blinks,
            "yawn_count": self.yawn_counter,
            "status": self.status,
            "landmarks": []
        }
        
        if not results.face_landmarks:
            self.closed_eye_counter = max(0, self.closed_eye_counter - 1)
            metrics["status"] = "No Face Detected"
            return metrics
            
        metrics["face_detected"] = True
        face_landmarks = results.face_landmarks[0]
        
        # Calculate EAR for left and right eyes
        left_ear = self.calculate_ear(face_landmarks, self.LEFT_EYE, img_w, img_h)
        right_ear = self.calculate_ear(face_landmarks, self.RIGHT_EYE, img_w, img_h)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Calculate MAR for mouth
        mar = self.calculate_mar(face_landmarks, self.MOUTH, img_w, img_h)
        
        # Drowsiness detection logic
        if avg_ear < self.ear_threshold:
            self.closed_eye_counter += 1
            if not self.eye_was_closed:
                self.eye_was_closed = True
        else:
            if self.eye_was_closed and self.closed_eye_counter >= 2:
                self.total_blinks += 1
            self.eye_was_closed = False
            self.closed_eye_counter = max(0, self.closed_eye_counter - 1)
            
        if self.closed_eye_counter >= self.consecutive_frames:
            self.is_drowsy = True
            self.status = "DROWSY ALERT!"
        else:
            self.is_drowsy = False
            self.status = "Alert / Awake"
            
        # Yawn detection logic
        if mar > self.mar_threshold:
            if not self.is_yawning:
                self.is_yawning = True
                self.yawn_counter += 1
        else:
            self.is_yawning = False

        # Key eye & mouth landmarks to send to frontend for optional rendering
        key_landmarks = []
        for idx in self.LEFT_EYE + self.RIGHT_EYE + self.MOUTH:
            lm = face_landmarks[idx]
            key_landmarks.append({"x": round(lm.x, 4), "y": round(lm.y, 4)})

        metrics.update({
            "ear": round(avg_ear, 3),
            "left_ear": round(left_ear, 3),
            "right_ear": round(right_ear, 3),
            "mar": round(mar, 3),
            "is_drowsy": self.is_drowsy,
            "is_yawning": self.is_yawning,
            "closed_eye_counter": self.closed_eye_counter,
            "blinks": self.total_blinks,
            "yawn_count": self.yawn_counter,
            "status": self.status,
            "landmarks": key_landmarks
        })
        
        return metrics

    def reset_stats(self):
        self.closed_eye_counter = 0
        self.total_blinks = 0
        self.yawn_counter = 0
        self.is_drowsy = False
        self.is_yawning = False
        self.status = "Normal"
