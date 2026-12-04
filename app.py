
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

from types import SimpleNamespace
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase


# =====================================
# 1. Pose Detector
# =====================================

class PoseDetector:
    def __init__(self):
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "pose_landmarker.task"
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                "ملف pose_landmarker.task غير موجود بجانب main.py"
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
        if getattr(self, "detector", None) is not None:
            self.detector.close()
            self.detector = None


# =====================================
# 2. Movement Analyzer
# =====================================

class MovementAnalyzer:
    def analyze(self, landmarks):
        if landmarks is None:
            return "Unknown"

        points = landmarks.landmark
        required_indices = [11, 12, 23, 24]

        for index in required_indices:
            if getattr(points[index], "visibility", 0.0) < 0.6:
                return "Unknown"

        left_shoulder = points[11]
        right_shoulder = points[12]
        left_hip = points[23]
        right_hip = points[24]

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
    def __init__(self, required_seconds=2.0):
        self.previous_posture = None
        self.change_time = None
        self.required_seconds = required_seconds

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

                if elapsed >= self.required_seconds:
                    self.previous_posture = posture
                    return "Check Required"

        else:
            self.change_time = None

        self.previous_posture = posture
        return "Normal Monitoring"


# =====================================
# 4. Telegram Alert Function
# =====================================

def send_alert(message, token=None, chat_id=None):

    if token is None or chat_id is None:
        try:
            token = st.secrets.get("TG_TOKEN", "")
            chat_id = st.secrets.get("CHAT_ID", "")
        except Exception:
            token = ""
            chat_id = ""

    if not token or not chat_id:
        raise RuntimeError(
            "إعدادات Telegram ناقصة: أضف TG_TOKEN و CHAT_ID إلى Streamlit Secrets."
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    response = requests.post(
        url,
        data={
            "chat_id": chat_id,
            "text": message
        },
        timeout=8
    )

    response.raise_for_status()
    return True


# =====================================
# 5. Live Camera Processor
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
        self.alarm_active = False

    def send_telegram_alert(self):

        message = (
            "تنبيه من ElderlyCare AI\n"
            "تم رصد وضعية أفقية مستمرة.\n"
            "يرجى الاطمئنان على الشخص والتحقق من حالته."
        )

        try:
            send_alert(
                message,
                self.token,
                self.chat_id
            )
            return True

        except (requests.RequestException, RuntimeError):
            return False
    def on_ended(self):
        if self.pose_detector is not None:
            self.pose_detector.close()
            self.pose_detector = None
    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        try:
            landmarks = self.pose_detector.detect_pose(image)

            posture = self.movement_analyzer.analyze(
                landmarks
            )

            status = self.fall_detector.detect(posture)

            self.latest_posture = posture
            self.latest_status = status

            if status == "Check Required":

                if not self.alert_sent:
                    self.alert_sent = self.send_telegram_alert()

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
                    0: "NOSE",
                    1: "L EYE INNER",
                    2: "L EYE",
                    3: "L EYE OUTER",
                    4: "R EYE INNER",
                    5: "R EYE",
                    6: "R EYE OUTER",
                    7: "L EAR",
                    8: "R EAR",
                    9: "MOUTH L",
                    10: "MOUTH R",
                    11: "L SHOULDER",
                    12: "R SHOULDER",
                    13: "L ELBOW",
                    14: "R ELBOW",
                    15: "L WRIST",
                    16: "R WRIST",
                    17: "L PINKY",
                    18: "R PINKY",
                    19: "L INDEX",
                    20: "R INDEX",
                    21: "L THUMB",
                    22: "R THUMB",
                    23: "L HIP",
                    24: "R HIP",
                    25: "L KNEE",
                    26: "R KNEE",
                    27: "L ANKLE",
                    28: "R ANKLE",
                    29: "L HEEL",
                    30: "R HEEL",
                    31: "L FOOT INDEX",
                    32: "R FOOT INDEX"
                }

                height, width = image.shape[:2]
                overlay = image.copy()

                left_items = [0, 1, 2, 3, 7, 9, 11, 13, 15,
                              17, 19, 21, 23, 25, 27, 29, 31]

                right_items = [4, 5, 6, 8, 10, 12, 14, 16,
                               18, 20, 22, 24, 26, 28, 30, 32]

                panel_width = min(165, width // 3)
                top = 45
                bottom = height - 15

                cv2.rectangle(
                    overlay, (0, top),
                    (panel_width, bottom), (20, 20, 20), -1
                )

                cv2.rectangle(
                    overlay, (width - panel_width, top),
                    (width, bottom), (20, 20, 20), -1
                )

                image[:] = cv2.addWeighted(
                    overlay, 0.72, image, 0.28, 0
                )

                for side, items in [
                    ("left", left_items),
                    ("right", right_items)
                ]:
                    for row, point_index in enumerate(items):
                        point = points[point_index]

                        if getattr(point, "visibility", 0.0) < 0.5:
                            continue

                        x = int(point.x * width)
                        y = int(point.y * height)

                        row_y = top + 18 + row * (
                            (bottom - top - 25) // len(items)
                        )

                        if side == "left":
                            text_x = 8
                            line_end = panel_width
                        else:
                            text_x = width - panel_width + 8
                            line_end = width - panel_width

                        cv2.circle(
                            image, (x, y), 5, color, -1
                        )

                        cv2.line(
                            image, (x, y),
                            (line_end, row_y),
                            color, 1
                        )

                        cv2.putText(
                            image,
                            bone_labels[point_index],
                            (text_x, row_y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA
                        )

            cv2.putText(
                image,
                f"Posture: {posture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.putText(
                image,
                f"Status: {status}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )
        except Exception as e:
            print("CAMERA ERROR:", repr(e))

            cv2.putText(
                image,
                "Pose processing error",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================
# 6. Alert Manager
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

                except (
                    requests.RequestException,
                    RuntimeError
                ):
                    pass

        else:
            self.alert_sent = False


# =====================================
# 7. Video Analyzer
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


# =====================================
# 8. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="ElderlyCare AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# 9. Dashboard Design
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


# =====================================
# 10. Sidebar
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


# =====================================
# 11. Home Page
# =====================================

if page == "الرئيسية":

    st.markdown("""
    <div style="text-align:center;padding:25px 10px 30px 10px;">
        <h1 style="color:#ffffff;font-size:34px;font-weight:800;margin-bottom:8px;">
            Welcome to <span style="color:#35c9c9;">ElderlyCare AI</span>
        </h1>
        <p style="color:#a9c7d8;font-size:16px;">Choose your monitoring method</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("""
        <div style="background:linear-gradient(145deg,#102b43,#16445c);
        border:1px solid #28718a;border-radius:20px;padding:30px 20px;
        text-align:center;min-height:220px;">
            <div style="font-size:48px;">🎥</div>
            <h2 style="color:white;">Upload Video</h2>
            <p style="color:#b7cfdd;">Analyze a recorded video</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Choose Video",
            key="home_video",
            use_container_width=True,
            on_click=set_page,
            args=("تحليل الفيديو",)
        )

    with col2:

        st.markdown("""
        <div style="background:linear-gradient(145deg,#102b43,#16445c);
        border:1px solid #28718a;border-radius:20px;padding:30px 20px;
        text-align:center;min-height:220px;">
            <div style="font-size:48px;">📷</div>
            <h2 style="color:white;">Live Camera</h2>
            <p style="color:#b7cfdd;">Start live posture monitoring</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Camera",
            key="home_camera",
            use_container_width=True,
            on_click=set_page,
            args=("الكاميرا المباشرة",)
        )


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
                suffix = (
                    os.path.splitext(video.name)[1]
                    or ".mp4"
                )

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp:

                    temp.write(video.getvalue())
                    video_path = temp.name

                with st.spinner("جاري تحليل الفيديو..."):

                    system = VideoAnalyzer(send_alert)
                    results = system.analyze_video(video_path)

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

                    if any(
                        item["status"] == "Check Required"
                        for item in results
                    ):

                        st.warning(
                            "تم رصد وضعية تحتاج إلى التحقق البشري. "
                            "يرجى الاطمئنان على الشخص."
                        )

                    elif last["status"] == "Normal Monitoring":

                        st.success(
                            "لم يرصد النظام وضعية تستدعي التحقق في آخر إطار."
                        )

                    else:
                        st.info(
                            "البيانات غير كافية لتحديد الوضعية."
                        )

                    st.info(
                        "هذه النتائج للمساعدة في المراقبة وليست تشخيصاً طبياً. "
                        "يجب التحقق البشري من أي حالة مقلقة."
                    )

                else:
                    st.warning(
                        "لم يتم العثور على إطارات قابلة للتحليل."
                    )

            except Exception as error:

                st.error(
                    f"حدث خطأ أثناء التحليل: {error}"
                )

            finally:

                if video_path and os.path.exists(video_path):
                    os.remove(video_path)


# =====================================
# 13. Live Camera Page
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

    try:
        token = st.secrets.get("TG_TOKEN", "")
        chat_id = st.secrets.get("CHAT_ID", "")
    except Exception:
        token = ""
        chat_id = ""

    if not token or not chat_id:

        st.warning(
            "إعدادات Telegram غير مكتملة. "
            "أضف TG_TOKEN و CHAT_ID إلى Streamlit Secrets "
            "لتفعيل التنبيهات."
        )

    ctx = webrtc_streamer(
        key=f"elderlycare-camera-{facing_mode}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },
        video_processor_factory=lambda: LiveCameraProcessor(
            token,
            chat_id
        ),
        media_stream_constraints={
            "video": {
                "facingMode": facing_mode,
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 20}
            },
            "audio": False
        },
        async_processing=True
    )

    @st.fragment(run_every="1s")
    def show_camera_status():
        if ctx.video_processor is None:
            st.info("بانتظار تشغيل الكاميرا...")
            return

        current_status = ctx.video_processor.latest_status

        if current_status == "Check Required":
            st.error("⚠️ تنبيه: الحالة تحتاج إلى تحقق بشري")
        else:
            st.info(f"حالة النظام: {current_status}")

        if "alarm_muted" not in st.session_state:
            st.session_state.alarm_muted = False

        alert_active = "true" if current_status == "Check Required" else "false"

        st.html(f"""
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <button id="enable_alarm"
                style="padding:12px;border:0;border-radius:8px;background:#16803c;color:white;">
                🔊 تفعيل الصوت
            </button>
            <button id="stop_alarm"
                style="padding:12px;border:0;border-radius:8px;background:#b42318;color:white;">
                🔇 إيقاف الصوت
            </button>
        </div>

        <script>
        (() => {{
            const active = {alert_active};
            const w = window;

            if (!w.elderAlarm) {{
                w.elderAlarm = {{
                    enabled: false,
                    muted: false,
                    context: null,
                    oscillator: null,
                    gain: null,
                    timer: null
                }};
            }}

            const a = w.elderAlarm;

            function stopTone() {{
                if (a.gain && a.context) {{
                    a.gain.gain.setValueAtTime(0, a.context.currentTime);
                }}
            }}

            function startTone() {{
                if (!a.enabled || a.muted || !active) {{
                    stopTone();
                    return;
                }}

                if (!a.context) {{
                    a.context = new AudioContext();
                    a.oscillator = a.context.createOscillator();
                    a.gain = a.context.createGain();
                    a.oscillator.frequency.value = 880;
                    a.gain.gain.value = 0;
                    a.oscillator.connect(a.gain);
                    a.gain.connect(a.context.destination);
                    a.oscillator.start();
                }}

                a.context.resume();
                if (a.timer) clearInterval(a.timer);

                let on = false;
                a.timer = setInterval(() => {{
                    on = !on;
                    a.gain.gain.setTargetAtTime(
                        on ? 0.08 : 0,
                        a.context.currentTime,
                        0.02
                    );
                }}, 350);
            }}

            document.getElementById("enable_alarm").onclick = () => {{
                a.enabled = true;
                a.muted = false;
                startTone();
            }};

            document.getElementById("stop_alarm").onclick = () => {{
                a.muted = true;
                if (a.timer) clearInterval(a.timer);
                a.timer = null;
                stopTone();
            }};

            if (active) {{
                startTone();
            }} else {{
                if (a.timer) clearInterval(a.timer);
                a.timer = null;
                stopTone();
            }}
        }})();
        </script>
        """, unsafe_allow_javascript=True)
        show_camera_status()

# =====================================
# 14. About Page
# =====================================

elif page == "حول النظام":

    st.markdown(
        '<div class="section-title">حول ElderlyCare AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ElderlyCare AI هو نظام تجريبي يعتمد على تقنيات الذكاء الاصطناعي
    وتحليل الصور لملاحظة وضعيات الجسم التي قد تحتاج إلى التحقق البشري.

    **التقنيات المستخدمة:**
    - Python
    - MediaPipe Pose
    - OpenCV
    - Streamlit
    - Streamlit WebRTC
    - Telegram Bot API

    **الهدف:**
    المساعدة في ملاحظة وضعيات الجسم التي قد تحتاج إلى التحقق البشري
    وإرسال تنبيه عند الحاجة.

    **تنويه:** النظام ليس جهازاً طبياً ولا يؤكد حدوث السقوط أو يضمن
    اكتشاف جميع الحالات. يجب التحقق البشري من أي تنبيه.
    """)
