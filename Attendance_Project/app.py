import os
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
CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")

os.makedirs(IMAGES_DIR, exist_ok=True)
if not os.path.exists(CSV_PATH):
    pd.DataFrame(columns=["Name", "Timestamp"]).to_csv(CSV_PATH, index=False)

# Built-in OpenCV Haar Cascade (no external downloads required)
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def extract_face_signature(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    # Pick largest detected face
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    face_roi = cv2.resize(gray[y:y+h, x:x+w], (128, 128))
    # Compute normalized LBP-style gradient & spatial histogram signature
    gx = cv2.Sobel(face_roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(face_roi, cv2.CV_32F, 0, 1, ksize=3)
    mag, _ = cv2.cartToPolar(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Divide face into 4x4 grid cells for spatial facial structure matching
    hists = []
    cell_h, cell_w = 32, 32
    for r in range(4):
        for c in range(4):
            patch = mag[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            hist = cv2.calcHist([patch], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            hists.append(hist.flatten())
    signature = np.concatenate(hists)
    return signature, (x, y, w, h)

@st.cache_resource
def load_known_faces():
    signatures, names = [], []
    for filename in os.listdir(IMAGES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(IMAGES_DIR, filename)
            img = cv2.imread(path)
            if img is not None:
                sig, _ = extract_face_signature(img)
                if sig is not None:
                    signatures.append(sig)
                    names.append(os.path.splitext(filename)[0].replace("_", " ").title())
    return signatures, names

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

known_sigs, known_names = load_known_faces()

st.subheader("2. Live Attendance Check-In")
camera_photo = st.camera_input("Capture frame to verify identity")

if camera_photo is not None:
    rgb_frame = np.array(Image.open(camera_photo).convert("RGB"))
    bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    sig, face_box = extract_face_signature(bgr_frame)

    if sig is None:
        st.warning("No face detected. Ensure good lighting and face the camera directly.")
    elif not known_sigs:
        st.warning("No reference profiles found. Register a face in the sidebar first.")
    else:
        best_score = -1.0
        best_name = "Unknown"
        for k_sig, k_name in zip(known_sigs, known_names):
            score = cv2.compareHist(sig.astype(np.float32), k_sig.astype(np.float32), cv2.HISTCMP_CORREL)
            if score > best_score:
                best_score = score
                best_name = k_name

        annotated = rgb_frame.copy()
        x, y, w, h = face_box

        if best_score >= 0.65:
            color = (0, 200, 0)
            ts = mark_attendance(best_name)
            st.success(f"Verified: **{best_name}** (Match Score: {best_score:.2f}) — Logged at `{ts}`")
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
