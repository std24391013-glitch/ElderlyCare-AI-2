import os
import time
import tempfile
import cv2
import mediapipe as mp
import streamlit as st
import requests

from types import SimpleNamespace
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PoseDetector:
    def __init__(self):
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "pose_landmarker.task"
        )

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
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
            return SimpleNamespace(landmark=results.pose_landmarks[0])

        return None

    def close(self):
        self.detector.close()


class MovementAnalyzer:
    def analyze(self, landmarks):
        if landmarks is None:
            return "Unknown"

        points = landmarks.landmark

        left_shoulder = points[11]
        right_shoulder = points[12]
        left_hip = points[23]
        right_hip = points[24]

        required_points = [
            left_shoulder, right_shoulder,
            left_hip, right_hip
        ]

        for point in required_points:
            if point.visibility < 0.6:
                return "Unknown"

        shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_x = (left_hip.x + right_hip.x) / 2
        hip_y = (left_hip.y + right_hip.y) / 2

        horizontal = abs(shoulder_x - hip_x)
        vertical = abs(shoulder_y - hip_y)

        if horizontal > vertical * 1.5:
            return "Possibly Horizontal"
        elif vertical > horizontal * 1.5:
            return "Possibly Upright"

        return "Uncertain"


class FallDetector:
    def __init__(self):
        self.previous_posture = None
        self.change_time = None

    def detect(self, posture):
        current_time = time.time()

        if posture in ["Unknown", "Uncertain"]:
            self.change_time = None
            self.previous_posture = posture
            return "Insufficient Data"

        if posture == "Possibly Horizontal":
            if self.previous_posture != "Possibly Horizontal":
                self.change_time = current_time
            elif self.change_time is not None:
                elapsed = current_time - self.change_time
                if elapsed >= 5:
                    self.previous_posture = posture
                    return "Check Required"
        else:
            self.change_time = None

        self.previous_posture = posture
        return "Normal Monitoring"


class AlertManager:
    def __init__(self, send_alert_function):
        self.send_alert = send_alert_function
        self.alert_sent = False

    def process_status(self, status):
        if status == "Check Required":
            if not self.alert_sent:
                self.send_alert(
                    "تنبيه من ElderlyCare AI\n"
                    "توجد وضعية تحتاج إلى التحقق.\n"
                    "يرجى الاطمئنان على كبير السن."
                )
                self.alert_sent = True
        else:
            self.alert_sent = False

        return status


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

        try:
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

        finally:
            cap.release()
            self.pose_detector.close()

        return results


# ==============================
# Streamlit Application
# ==============================

st.set_page_config(
    page_title="ElderlyCare AI",
    page_icon="🏥"
)

st.title("🏥 ElderlyCare AI")
st.write(
    "نظام ذكي لتحليل وضعية الجسم وإرسال تنبيهات عند الحاجة للتحقق."
)


def send_alert(message):
    token = st.secrets["TG_TOKEN"]
    chat_id = st.secrets["CHAT_ID"]

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    response = requests.post(
        url,
        data={"chat_id": chat_id, "text": message},
        timeout=20
    )

    response.raise_for_status()


video = st.file_uploader(
    "ارفع فيديو للتحليل",
    type=["mp4", "avi", "mov"]
)

if st.button("ابدأ التحليل"):
    if video is None:
        st.warning("يرجى رفع فيديو أولاً")
    else:
        video_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp:
                temp.write(video.read())
                video_path = temp.name

            with st.spinner("جاري تحليل الفيديو..."):
                system = VideoAnalyzer(send_alert)
                results = system.analyze_video(video_path)

            st.success("اكتمل تحليل الفيديو")
            st.write("عدد الإطارات:", len(results))

            if results:
                st.write("آخر وضعية:", results[-1]["posture"])
                st.write("حالة النظام:", results[-1]["status"])

            st.info("النتيجة تحتاج إلى تحقق بشري.")

        except Exception as e:
            st.error(f"حدث خطأ: {e}")

        finally:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
