"""
Virtual Try-On for Spectacles — Computer Vision Portfolio Project
Author: Meerab Fatima

Two modes:
  1. Photo Upload  — upload/take a picture, glasses overlaid instantly
  2. Live Webcam   — real-time try-on using streamlit-webrtc
"""

import os
import cv2
import av
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer, RTCConfiguration, WebRtcMode

from utils.face_utils import FaceMeshDetector, overlay_glasses, classify_face_shape

st.set_page_config(page_title="Virtual Try-On | Spectacles", page_icon="🕶️", layout="wide")

st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00c6ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle { color: #9aa0a6; font-size: 1.05rem; margin-top: 0; }
    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        backdrop-filter: blur(6px);
    }
    div[data-testid="stImage"] img { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🕶️ Virtual Try-On for Spectacles</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Computer Vision-based AR glasses try-on — MediaPipe + OpenCV</p>', unsafe_allow_html=True)
st.write("")

GLASSES_DIR = os.path.join(os.path.dirname(__file__), "assets", "glasses")
GLASSES_OPTIONS = {
    "Wayfarer": "wayfarer.png",
    "Round": "round.png",
    "Cat-Eye": "cat_eye.png",
    "Aviator": "aviator.png",
    "Real Eyeglasses": "eyeglasses.png",
    "Real Round": "round_glasses.png",
    "Real Wayfarer": "ray-ban_wayfaree.png",
}

with st.sidebar:
    st.header("⚙️ Controls")
    selected_style = st.selectbox("Choose a frame style", list(GLASSES_OPTIONS.keys()))
    show_face_shape = st.checkbox("Detect face shape & recommend frames", value=True)
    width_scale = st.slider("Frame width adjustment", 1.8, 2.8, 2.35, 0.05)
    y_offset = st.slider("Vertical position adjustment", -0.2, 0.4, 0.15, 0.01)
    st.caption("Tune these if the glasses look too big/small or too high/low on your face.")

glasses_path = os.path.join(GLASSES_DIR, GLASSES_OPTIONS[selected_style])
glasses_img = cv2.imread(glasses_path, cv2.IMREAD_UNCHANGED)


def process_frame(bgr_image, detector):
    landmarks = detector.get_landmarks(bgr_image)
    shape_info = None
    if landmarks is not None:
        bgr_image = overlay_glasses(bgr_image, glasses_img, landmarks,
                                     width_scale=width_scale, y_offset_ratio=y_offset)
        if show_face_shape:
            shape_info = classify_face_shape(landmarks)
    return bgr_image, shape_info


tab1, tab2 = st.tabs(["📷 Photo Upload", "🎥 Live Webcam"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Upload or capture a photo")
        upload_method = st.radio("Source", ["Upload a file", "Use camera"], horizontal=True, label_visibility="collapsed")
        image_file = None
        if upload_method == "Upload a file":
            image_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        else:
            image_file = st.camera_input("Take a photo")

    with col_b:
        st.markdown("#### Result")
        if image_file is not None:
            pil_img = Image.open(image_file).convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            detector = FaceMeshDetector(static_mode=True)
            result_bgr, shape_info = process_frame(bgr, detector)
            detector.close()

            result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
            st.image(result_rgb, use_container_width=True)

            if shape_info:
                shape, recs = shape_info
                st.success(f"**Detected face shape:** {shape}  \n**Recommended styles:** {', '.join(recs)}")
            elif shape_info is None and show_face_shape:
                st.warning("No face detected — try a clearer, front-facing photo.")

            success, buf = cv2.imencode(".png", result_bgr)
            if success:
                st.download_button("⬇️ Download result", data=buf.tobytes(),
                                    file_name="glasses_tryon.png", mime="image/png")
        else:
            st.info("Upload a photo or take one with your camera to see the try-on.")

with tab2:
    st.markdown("#### Real-time try-on")
    st.caption("Click **Start** and allow camera access. Runs entirely in your browser session.")

    RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        if "webcam_detector" not in st.session_state:
            st.session_state["webcam_detector"] = FaceMeshDetector(static_mode=False)
        img = frame.to_ndarray(format="bgr24")
        img, _ = process_frame(img, st.session_state["webcam_detector"])
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    webrtc_streamer(
        key="glasses-tryon-webcam",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

st.write("")
st.markdown("---")
st.caption("Built with MediaPipe Face Mesh + OpenCV + Streamlit · Portfolio project by Meerab Fatima")