
import streamlit as st
import tempfile
import requests

from video_analyzer import VideoAnalyzer

st.set_page_config(
    page_title="ElderlyCare AI",
    page_icon="🏥"
)

st.title("🏥 ElderlyCare AI")
st.write("نظام ذكي لتحليل وضعية الجسم وإرسال تنبيهات عند الحاجة للتحقق.")

def send_alert(message):
    token = st.secrets["TG_TOKEN"]
    chat_id = st.secrets["CHAT_ID"]

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    requests.post(url, data={
        "chat_id": chat_id,
        "text": message
    }, timeout=20)

video = st.file_uploader(
    "ارفع فيديو للتحليل",
    type=["mp4", "avi", "mov"]
)

if st.button("ابدأ التحليل"):
    if video is None:
        st.warning("يرجى رفع فيديو أولاً")
    else:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp:
            temp.write(video.read())
            video_path = temp.name

        try:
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
