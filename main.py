
import os
import time
import tempfile

import cv2
import mediapipe as mp
import streamlit as st
import streamlit.components.v1 as components
import requests
import av
import plotly.graph_objects as go

from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase

from types import SimpleNamespace
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================
# 1. Pose Detector
# =====================================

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

        self.detector = vision.PoseLandmarker.create_from_options(
            options
        )

    def detect_pose(self, frame):
        if frame is None:
            return None

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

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


# =====================================
# 2. Movement Analyzer
# =====================================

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
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip
        ]

        for point in required_points:
            if point.visibility < 0.6:
                return "Unknown"

        shoulder_x = (
            left_shoulder.x + right_shoulder.x
        ) / 2

        shoulder_y = (
            left_shoulder.y + right_shoulder.y
        ) / 2

        hip_x = (
            left_hip.x + right_hip.x
        ) / 2

        hip_y = (
            left_hip.y + right_hip.y
        ) / 2

        horizontal = abs(shoulder_x - hip_x)
        vertical = abs(shoulder_y - hip_y)

        if horizontal > vertical * 1.5:
            return "Possibly Horizontal"

        elif vertical > horizontal * 1.5:
            return "Possibly Upright"

        return "Uncertain"


# =====================================
# 3. Fall Detector
# =====================================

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

                if elapsed >= 2:
                    self.previous_posture = posture
                    return "Check Required"

        else:
            self.change_time = None

        self.previous_posture = posture

        return "Normal Monitoring"
        # =====================================
# Live Camera Processor
# =====================================


class LiveCameraProcessor(VideoProcessorBase):

    def __init__(self, token, chat_id):
        self.pose_detector = PoseDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.fall_detector = FallDetector()

        self.token = token
        self.chat_id = chat_id

        self.alert_sent = False
        self.latest_posture = "Waiting"
        self.latest_status = "Waiting"

    def send_telegram_alert(self):
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"

        message = (
            "تنبيه من ElderlyCare AI\n"
            "تم رصد وضعية أفقية مستمرة.\n"
            "يرجى الاطمئنان على الشخص والتحقق من حالته."
        )

        try:
            response = requests.post(
                url,
                data={
                    "chat_id": self.chat_id,
                    "text": message
                },
                timeout=3
            )
            response.raise_for_status()
            return True

        except requests.RequestException:
            return False

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        landmarks = self.pose_detector.detect_pose(image)
        posture = self.movement_analyzer.analyze(landmarks)
        status = self.fall_detector.detect(posture)

        self.latest_posture = posture
        self.latest_status = status

        if status == "Check Required":
            if not self.alert_sent:
                if self.send_telegram_alert():
                    self.alert_sent = True
        else:
            self.alert_sent = False

        if status == "Check Required":
            color = (0, 0, 255)
        elif status == "Insufficient Data":
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)

        if landmarks is not None:
            points = landmarks.landmark

            connections = [
                (11, 12),
                (11, 13), (13, 15),
                (12, 14), (14, 16),
                (11, 23), (12, 24),
                (23, 24),
                (23, 25), (25, 27),
                (24, 26), (26, 28),
                (27, 29), (29, 31),
                (28, 30), (30, 32)
            ]

            
            height, width = image.shape[:2]

            bone_labels = {
                0: "الرأس",
                11: "الكتف الأيسر",
                12: "الكتف الأيمن",
                13: "المرفق الأيسر",
                14: "المرفق الأيمن",
                15: "الرسغ الأيسر",
                16: "الرسغ الأيمن",
                23: "الورك الأيسر",
                24: "الورك الأيمن",
                25: "الركبة اليسرى",
                26: "الركبة اليمنى",
                27: "الكاحل الأيسر",
                28: "الكاحل الأيمن"
            }

            for start, end in connections:
                p1 = points[start]
                p2 = points[end]

                if p1.visibility >= 0.5 and p2.visibility >= 0.5:
                    x1 = int(p1.x * width)
                    y1 = int(p1.y * height)
                    x2 = int(p2.x * width)
                    y2 = int(p2.y * height)

                    cv2.line(
                        image, (x1, y1), (x2, y2),
                        (25, 25, 25), 11
                    )

                    cv2.line(
                        image, (x1, y1), (x2, y2),
                        color, 6
                    )

            for point_index, point in enumerate(points):
                if point.visibility >= 0.5:
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(image, (x, y), 5, color, -1)

                    if point_index in bone_labels:
                        cv2.putText(
                            image,
                            bone_labels[point_index],
                            (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35,
                            color,
                            1
                        )

        cv2.putText(
            image,
            f"Posture: {posture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            image,
            f"Status: {status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

# =====================================
# 4. Alert Manager
# =====================================

class AlertManager:

    def __init__(self, send_alert_function):
        self.send_alert_function = send_alert_function
        self.alert_sent = False

    def process_status(self, status):

        if status == "Check Required":

            if not self.alert_sent:
                try:
                    self.send_alert_function(
                        "تنبيه من ElderlyCare AI\n"
                        "تم رصد وضعية أفقية مستمرة.\n"
                        "يرجى التحقق من حالة الشخص."
                    )
                    self.alert_sent = True

                except requests.RequestException:
                    pass

        else:
            self.alert_sent = False    
# =====================================
# 5. Video Analyzer
# =====================================

class VideoAnalyzer:
    def __init__(self, send_alert_function):
        self.pose_detector = PoseDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.fall_detector = FallDetector()

        self.alert_manager = AlertManager(
            send_alert_function
        )

    def analyze_video(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            self.pose_detector.close()
            raise ValueError("تعذر فتح الفيديو")

        frame_count = 0
        results = []

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_count += 1

                landmarks = self.pose_detector.detect_pose(
                    frame
                )

                posture = self.movement_analyzer.analyze(
                    landmarks
                )

                status = self.fall_detector.detect(
                    posture
                )

                self.alert_manager.process_status(
                    status
                )

                results.append({
                    "frame": frame_count,
                    "posture": posture,
                    "status": status
                })

        finally:
            cap.release()
            self.pose_detector.close()

        return results


# =====================================
# 6. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="ElderlyCare AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# 7. Professional Dashboard Design
# =====================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Cairo', sans-serif;
}

.stApp {
    background: radial-gradient(circle at top right, #123b58, #061326 55%, #020817);
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2440, #061326);
    border-right: 1px solid #087e9b;
}

.hero {
    background: linear-gradient(110deg, #082b4d, #07516a);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #00c5df;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px #00bcd433;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #c6eaf4;
    font-size: 17px;
}

.stat-card {
    background: linear-gradient(135deg, #102c4b, #123d5b);
    border: 1px solid #087e9b;
    border-radius: 18px;
    padding: 23px;
    min-height: 125px;
    box-shadow: 0 5px 20px #001a3040;
}

.stat-title {
    color: #a8c9dc;
    font-size: 15px;
}

.stat-value {
    color: #ffffff;
    font-size: 24px;
    font-weight: 800;
    margin-top: 12px;
}

.section-title {
    color: #e8faff;
    font-size: 23px;
    font-weight: 800;
    margin: 28px 0 15px 0;
}

div.stButton > button {
    background: linear-gradient(100deg, #00b9bd, #087fae);
    color: white;
    border: 1px solid #25dbea;
    border-radius: 13px;
    min-height: 48px;
    font-weight: 800;
    transition: 0.25s;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #00d5c8, #079bc4);
    color: white;
    border: 1px solid #ffffff;
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    background: #102943;
    border: 1px dashed #16b9d0;
    border-radius: 16px;
    padding: 15px;
}

div[data-testid="stAlert"] {
    border-radius: 13px;
}

[data-testid="stMetric"] {
    background: #102943;
    border: 1px solid #087e9b;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #1b526c;
}

</style>
""", unsafe_allow_html=True)
#======================
# 8. Telegram Alert Function
# =====================================

def send_alert(message):

    token = st.secrets["TG_TOKEN"]
    chat_id = st.secrets["CHAT_ID"]

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    response = requests.post(
        url,
        data={
            "chat_id": chat_id,
            "text": message
        },
        timeout=20
    )

    response.raise_for_status()


# =====================================
# 9. Sidebar
# =====================================
if "page_choice" not in st.session_state:
    st.session_state.page_choice = "الرئيسية"
with st.sidebar:

    st.markdown("## 🏥 ElderlyCare AI")

    st.caption("AI HEALTH MONITORING")

    st.divider()

    page = st.radio(
    "القائمة الرئيسية",
    [
        "الرئيسية",
        "تحليل الفيديو",
        "الكاميرا المباشرة",
        "حول النظام"
    ],
    key="page_choice"
    )
    st.divider()

    st.markdown("### حالة النظام")

    st.success("النظام جاهز للعمل")

    st.caption("ElderlyCare AI © 2026")

def set_page(page_name):
    st.session_state.page_choice = page_name
#

# =====================================
# 11. Home Page
# =====================================

if page == "الرئيسية":

    st.markdown("""
    <div style="
        text-align:center;
        padding:25px 10px 30px 10px;
    ">
        <h1 style="
            color:#ffffff;
            font-size:34px;
            font-weight:800;
            margin-bottom:8px;
        ">
            Welcome to
            <span style="color:#35c9c9;">ElderlyCare AI</span>
        </h1>
        <p style="color:#a9c7d8;font-size:16px;">
            Choose your monitoring method
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    # Upload Video Card
    with col1:

        st.markdown("""
        <div style="
            background:linear-gradient(145deg,#102b43,#16445c);
            border:1px solid #28718a;
            border-radius:20px;
            padding:30px 20px;
            text-align:center;
            min-height:220px;
        ">
            <div style="font-size:48px;">🎥</div>
            <h2 style="color:white;">Upload Video</h2>
            <p style="color:#b7cfdd;">
                Analyze a recorded video
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Choose Video",
            key="home_video",
            use_container_width=True,
            on_click=set_page,
            args=("تحليل الفيديو",)
        )

    # Live Camera Card
    with col2:

        st.markdown("""
        <div style="
            background:linear-gradient(145deg,#102b43,#16445c);
            border:1px solid #28718a;
            border-radius:20px;
            padding:30px 20px;
            text-align:center;
            min-height:220px;
        ">
            <div style="font-size:48px;">📷</div>
            <h2 style="color:white;">Live Camera</h2>
            <p style="color:#b7cfdd;">
                Start live posture monitoring
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Camera",
            key="home_camera",
            use_container_width=True,
            on_click=set_page,
            args=("الكاميرا المباشرة",)
        )
    fig = go.Figure(data=[
    go.Scatter3d(
        x=[0, 1, 2],
        y=[0, 1, 0],
        z=[0, 1, 2],
        mode="lines+markers"
    )
])

    fig.update_layout(
    title="3D Test",
    height=400
)

    st.plotly_chart(fig, use_container_width=True)
# =====================================
# 12. Video Analysis Page
# =====================================

elif page == "تحليل الفيديو":

    st.markdown(
        '<div class="section-title">🎥 تحليل الفيديو</div>',
        unsafe_allow_html=True
    )

    st.write(
        "ارفع مقطع فيديو ليقوم النظام بتحليل وضعية الجسم."
    )

    video = st.file_uploader(
        "اختر ملف الفيديو",
        type=["mp4", "avi", "mov"]
    )

    if video is not None:
        st.video(video)

    if st.button("🚀 ابدأ تحليل الفيديو"):

        if video is None:

            st.warning("يرجى رفع فيديو أولاً.")

        else:

            video_path = None

            try:
                suffix = os.path.splitext(video.name)[1]

                if not suffix:
                    suffix = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp:

                    temp.write(video.getvalue())
                    video_path = temp.name

                with st.spinner("جاري تحليل الفيديو..."):

                    system = VideoAnalyzer(send_alert)

                    results = system.analyze_video(
                        video_path
                    )

                if results:

                    last = results[-1]

                    st.success(
                        "اكتمل تحليل الفيديو بنجاح"
                    )

                    st.markdown(
                        '<div class="section-title">نتائج التحليل</div>',
                        unsafe_allow_html=True
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "عدد الإطارات",
                        len(results)
                    )

                    c2.metric(
                        "آخر وضعية",
                        last["posture"]
                    )

                    c3.metric(
                        "حالة النظام",
                        last["status"]
                    )

                    if last["status"] == "Check Required":

                        st.warning(
                            "توجد وضعية تحتاج إلى التحقق البشري. "
                            "تم إرسال التنبيه إلى Telegram."
                        )

                    elif last["status"] == "Normal Monitoring":

                        st.success(
                            "النظام لم يرصد حالة تستدعي التحقق حالياً."
                        )

                    else:

                        st.info(
                            "البيانات غير كافية لتحديد الوضعية."
                        )

                    st.info(
                        "هذه النتائج مساعدة للمراقبة وليست تشخيصاً طبياً. "
                        "يجب التحقق البشري من أي حالة مقلقة."
                    )

                else:

                    st.warning(
                        "لم يتم العثور على إطارات قابلة للتحليل."
                    )

            except Exception as e:

                st.error(
                    f"حدث خطأ أثناء التحليل: {e}"
                )

            finally:

                if video_path and os.path.exists(video_path):
                    os.remove(video_path)

# =====================================
# Live Camera Page
# =====================================

elif page == "الكاميرا المباشرة":

    st.markdown(
        '<div class="section-title">📷 الكاميرا المباشرة</div>',
        unsafe_allow_html=True
    )

    st.write(
        "اختر الكاميرا لبدء مراقبة وضعية الجسم وتحليل الحركة."
    )

    camera_choice = st.selectbox(
        "اختر نوع الكاميرا",
        ["الخلفية", "الأمامية"]
    )

    facing_mode = (
        "environment"
        if camera_choice == "الخلفية"
        else "user"
    )

    token = st.secrets["TG_TOKEN"]
    chat_id = st.secrets["CHAT_ID"]
    webrtc_streamer(
        key=f"elderlycare-camera-{facing_mode}",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: LiveCameraProcessor(
            token,
            chat_id
        ),
        media_stream_constraints={
            "video": {
                "facingMode": facing_mode,
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        },
        async_processing=True
    )
    st.markdown("### 🦴 الهيكل العظمي ثلاثي الأبعاد")

    with open("skeleton_viewer.html", "r", encoding="utf-8") as file:
        skeleton_html = file.read()

    components.html(
    "<h1 style='color:white;background:#123b58;padding:30px;'>اختبار عرض الهيكل يعمل</h1>",
    height=200,
    scrolling=False
    )
    
    # =====================================
# 13. About Page
# =====================================
elif page == "حول النظام":

    st.markdown(
        '<div class="section-title">حول ElderlyCare AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ElderlyCare AI هو نظام تجريبي يعتمد على تقنيات الذكاء الاصطناعي
    وتحليل الصور لمراقبة وضعية الجسم.

    **التقنيات المستخدمة:**

    - Python
    - MediaPipe Pose
    - OpenCV
    - Streamlit
    - Telegram Bot API

    **الهدف:**

    المساعدة في ملاحظة وضعيات الجسم التي قد تحتاج إلى
    التحقق البشري وإرسال تنبيه عند الحاجة.
    """)
