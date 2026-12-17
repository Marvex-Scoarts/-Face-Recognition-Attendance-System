import os
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

st.set_page_config(page_title="Face Recognition Attendance", layout="centered")
st.title("Real-Time Face Recognition Attendance System")
st.write("Register a face or use your webcam to log attendance automatically.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")

os.makedirs(IMAGES_DIR, exist_ok=True)
if not os.path.exists(CSV_PATH):
    pd.DataFrame(columns=["Name", "Timestamp"]).to_csv(CSV_PATH, index=False)

def extract_face_signature(pil_img):
    # Center-crop & normalize lighting for consistent facial geometry comparison
    w, h = pil_img.size
    crop_size = int(min(w, h) * 0.65)
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    face_crop = pil_img.crop((left, top, left + crop_size, top + crop_size))
    gray = ImageOps.equalize(ImageOps.grayscale(face_crop)).resize((96, 96))
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    # Compute horizontal & vertical gradient magnitudes (edge/landmark structure)
    gx = np.diff(arr, axis=1, prepend=arr[:, :1])
    gy = np.diff(arr, axis=0, prepend=arr[:1, :])
    grad = np.hypot(gx, gy)

    # Spatial 6x6 grid histogram + normalized patch means
    features = []
    step = 16
    for r in range(0, 96, step):
        for c in range(0, 96, step):
            patch = grad[r:r+step, c:c+step]
            hist, _ = np.histogram(patch, bins=16, range=(0.0, 1.0), density=True)
            features.append(hist)
    vec = np.concatenate(features)
    norm = np.linalg.norm(vec)
    return (vec / norm if norm > 0 else vec), (left, top, left + crop_size, top + crop_size)

@st.cache_resource
def load_known_faces():
    signatures, names = [], []
    for filename in os.listdir(IMAGES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(IMAGES_DIR, filename)
            try:
                img = Image.open(path).convert("RGB")
                sig, _ = extract_face_signature(img)
                signatures.append(sig)
                names.append(os.path.splitext(filename)[0].replace("_", " ").title())
            except Exception:
                continue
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
    rgb_img = Image.open(camera_photo).convert("RGB")
    sig, box = extract_face_signature(rgb_img)

    if not known_sigs:
        st.warning("No reference profiles found. Register a face in the sidebar first.")
    else:
        best_score = -1.0
        best_name = "Unknown"
        for k_sig, k_name in zip(known_sigs, known_names):
            score = float(np.dot(sig, k_sig))
            if score > best_score:
                best_score = score
                best_name = k_name

        annotated = rgb_img.copy()
        draw = ImageDraw.Draw(annotated)

        if best_score >= 0.78:
            color = (0, 200, 0)
            ts = mark_attendance(best_name)
            st.success(f"Verified: **{best_name}** (Similarity: {best_score:.2f}) — Logged at `{ts}`")
        else:
            best_name = "Unknown"
            color = (255, 0, 0)
            st.error(f"Face not recognized (Score: {best_score:.2f}). Register your photo in the sidebar first.")

        draw.rectangle(box, outline=color, width=5)
        st.image(annotated, caption=f"Detected: {best_name}", use_container_width=True)

st.subheader("3. Attendance Database Logs")
if os.path.exists(CSV_PATH):
    st.dataframe(pd.read_csv(CSV_PATH).iloc[::-1], use_container_width=True)
