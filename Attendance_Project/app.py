import os
import urllib.request
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Face Recognition Attendance", layout="centered")
st.title("Real-Time Face Recognition Attendance System")
st.write("Register a face or use your webcam to log attendance automatically.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
if not os.path.exists(CSV_PATH):
    pd.DataFrame(columns=["Name", "Timestamp"]).to_csv(CSV_PATH, index=False)

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

YUNET_URL = (
    "https://huggingface.co"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://huggingface.co"
    "face_recognition_sface_2021dec.onnx"
)

@st.cache_resource
def load_models():
    for path, url in [(YUNET_PATH, YUNET_URL), (SFACE_PATH, SFACE_URL)]:
        # Remove corrupted/incomplete files under 50KB
        if os.path.exists(path) and os.path.getsize(path) < 50_000:
            os.remove(path)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
    return detector, recognizer

detector, recognizer = load_models()

def get_face_feature(bgr_img):
    h, w, _ = bgr_img.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr_img)
    if faces is None or len(faces) == 0:
        return None, None
    aligned = recognizer.alignCrop(bgr_img, faces[0])
    feature = recognizer.feature(aligned)
    return feature, faces[0]

@st.cache_resource
def load_known_faces():
    features, names = [], []
    for filename in os.listdir(IMAGES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(IMAGES_DIR, filename)
            img = cv2.imread(path)
            if img is not None:
                feat, _ = get_face_feature(img)
                if feat is not None:
                    features.append(feat)
                    names.append(os.path.splitext(filename)[0].replace("_", " ").title())
    return features, names

def mark_attendance(name):
    df = pd.read_csv(CSV_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.concat([df, pd.DataFrame([{"Name": name, "Timestamp": now}])], ignore_index=True)
    df.to_csv(CSV_PATH, index=False)
    return now

st.sidebar.header("1. Register New Face")
new_name = st.sidebar.text_input("Full Name")
uploaded_ref = st.sidebar.file_uploader("Upload clear headshot", type=["jpg", "jpeg", "png"])

if st.sidebar.button("Save Profile") and new_name and uploaded_ref:
    safe_name = new_name.strip().lower().replace(" ", "_")
    save_path = os.path.join(IMAGES_DIR, f"{safe_name}.jpg")
    Image.open(uploaded_ref).convert("RGB").save(save_path)
    st.cache_resource.clear()
    st.sidebar.success(f"Registered {new_name}!")

known_features, known_names = load_known_faces()

st.subheader("2. Live Attendance Check-In")
camera_photo = st.camera_input("Capture frame to verify identity")

if camera_photo is not None:
    rgb_frame = np.array(Image.open(camera_photo).convert("RGB"))
    bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    feat, face_box = get_face_feature(bgr_frame)

    if feat is None:
        st.warning("No face detected. Ensure good lighting and face the camera directly.")
    elif not known_features:
        st.warning("No reference profiles found. Register a face in the sidebar first.")
    else:
        best_score = -1.0
        best_name = "Unknown"
        for k_feat, k_name in zip(known_features, known_names):
            score = recognizer.match(feat, k_feat, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_score = score
                best_name = k_name

        annotated = rgb_frame.copy()
        x, y, w, h = map(int, face_box[:4])

        if best_score >= 0.363:
            color = (0, 200, 0)
            ts = mark_attendance(best_name)
            st.success(f"Verified: **{best_name}** (Confidence: {best_score:.2f}) — Logged at `{ts}`")
        else:
            best_name = "Unknown"
            color = (255, 0, 0)
            st.error("Face not recognized. Register your photo in the sidebar to test.")

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
        cv2.putText(annotated, best_name, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        st.image(annotated, caption="Processed Frame", use_container_width=True)

st.subheader("3. Attendance Database Logs")
if os.path.exists(CSV_PATH):
    st.dataframe(pd.read_csv(CSV_PATH).iloc[::-1], use_container_width=True)
