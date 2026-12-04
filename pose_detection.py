import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from types import SimpleNamespace

class PoseDetector:

    def __init__(self):
        model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "pose_landmarker.task"
        )

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5
        )

        self.detector = vision.PoseLandmarker.create_from_options(options)

    def detect_pose(self, frame):
        if frame is None:
            return None

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        results = self.detector.detect(mp_image)

        if results.pose_landmarks:
            return SimpleNamespace(
                landmark=results.pose_landmarks[0]
            )

        return None

    def close(self):
        self.detector.close()
