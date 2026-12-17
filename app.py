import os
from datetime import datetime
import cv2
import face_recognition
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


@st.cache_resource
def load_known_faces():
    encodings = []
    names = []
    for filename in os.listdir(IMAGES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(IMAGES_DIR, filename)
            img = face_recognition.load_image_file(path)
            face_encs = face_recognition.face_encodings(img)
            if face_encs:
                encodings.append(face_encs[0])
                names.append(os.path.splitext(filename)[0].replace("_", " ").title())
    return encodings, names


def mark_attendance(name):
    df = pd.read_csv(CSV_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_entry = pd.DataFrame([{"Name": name, "Timestamp": now}])
    df = pd.concat([df, new_entry], ignore_index=True)
    df.to_csv(CSV_PATH, index=False)
    return now


# Sidebar: Allow visitors/founders to register their own face to test live
st.sidebar.header("1. Register New Face")
new_name = st.sidebar.text_input("Full Name")
uploaded_ref = st.sidebar.file_uploader("Upload clear headshot", type=["jpg", "jpeg", "png"])

if st.sidebar.button("Save Profile") and new_name and uploaded_ref:
    safe_name = new_name.strip().lower().replace(" ", "_")
    save_path = os.path.join(IMAGES_DIR, f"{safe_name}.jpg")
    Image.open(uploaded_ref).convert("RGB").save(save_path)
    st.cache_resource.clear()
    st.sidebar.success(f"Registered {new_name}!")

known_encodings, known_names = load_known_faces()

# Main Area: Browser Webcam Capture
st.subheader("2. Live Attendance Check-In")
camera_photo = st.camera_input("Capture frame to verify identity")

if camera_photo is not None:
    image = Image.open(camera_photo).convert("RGB")
    rgb_frame = np.array(image)

    # Downscale to 25% for fast processing (matching your original logic)
    small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)
    face_locations = face_recognition.face_locations(small_frame)
    face_encodings = face_recognition.face_encodings(small_frame, face_locations)

    if not face_encodings:
        st.warning("No face detected. Ensure good lighting and face the camera directly.")
    elif not known_encodings:
        st.warning("No reference profiles found. Register a face in the sidebar first.")
    else:
        annotated_frame = rgb_frame.copy()
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_idx = np.argmin(face_distances)

            name = "Unknown"
            color = (255, 0, 0)

            if matches[best_match_idx]:
                name = known_names[best_match_idx]
                color = (0, 200, 0)
                timestamp = mark_attendance(name)
                st.success(f"Verified: **{name}** — Logged at `{timestamp}`")
            else:
                st.error("Face not recognized. Register your photo in the sidebar to test.")

            # Scale coordinates back up by 4x
            top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4
            cv2.rectangle(annotated_frame, (left, top), (right, bottom), color, 3)
            cv2.putText(annotated_frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        st.image(annotated_frame, caption="Processed Frame", use_container_width=True)

# Live Attendance Logs Table
st.subheader("3. Attendance Database Logs")
if os.path.exists(CSV_PATH):
    st.dataframe(pd.read_csv(CSV_PATH).iloc[::-1], use_container_width=True)
