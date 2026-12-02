
import cv2

from pose_detection import PoseDetector
from movement_analysis import MovementAnalyzer
from fall_detection import FallDetector
from alert_manager import AlertManager


class VideoAnalyzer:

    def __init__(self, send_alert_function):
        self.pose_detector = PoseDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.fall_detector = FallDetector()
        self.alert_manager = AlertManager(send_alert_function)

    def analyze_video(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("تعذر فتح الفيديو")

        frame_count = 0
        results = []

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            landmarks = self.pose_detector.detect_pose(frame)

            posture = self.movement_analyzer.analyze(landmarks)

            status = self.fall_detector.detect(posture)

            self.alert_manager.process_status(status)

            results.append({
                "frame": frame_count,
                "posture": posture,
                "status": status
            })

        cap.release()
        self.pose_detector.close()

        return results
