import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import os

# ============================================
# Page settings
# ============================================
st.set_page_config(page_title="Pothole Detection", page_icon="🕳️", layout="centered")

st.title("Pothole Detection 🕳️")
st.write("Upload a picture of the road, and the model will show the potholes in it.")

# ============================================
# Load model (once only, not on every page refresh)
# ============================================
MODEL_PATH = "best.pt"  # change the path if the model is elsewhere

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error(f"⚠️ Model not found at: {MODEL_PATH}\nPlace best.pt in the same folder as the app or update the path in the code.")
    st.stop()

model = load_model()

# ============================================
# Sidebar settings
# ============================================
st.sidebar.header("⚙️ Settings")
confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.15,   
    step=0.05,
    help="Lower values detect more potholes (but may include more false positives)."
)

# ============================================
# Image upload
# ============================================
uploaded_file = st.file_uploader("Upload an image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show original image
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    # Save the image temporarily to run prediction on it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        image.save(tmp_file.name)
        tmp_path = tmp_file.name

    # ============================================
    # Run the model
    # ============================================
    with st.spinner("Detecting potholes..."):
        results = model.predict(tmp_path, conf=confidence, verbose=False)

    result = results[0]
    boxes = result.boxes

    # Show image with boxes drawn
    result_img = result.plot()  # numpy array in BGR
    result_img = result_img[:, :, ::-1]  # convert BGR to RGB

    with col2:
        st.subheader("Detection Result")
        st.image(result_img, use_container_width=True)

    # ============================================
    # Show details
    # ============================================
    st.markdown("---")
    num_potholes = len(boxes)

    if num_potholes == 0:
        st.info("✅ No potholes detected in this image.")
    else:
        st.success(f"🕳️ Detected **{num_potholes}** pothole(s) in the image")

        for i, box in enumerate(boxes):
            conf_score = box.conf[0].item()
            coords = box.xyxy[0].tolist()
            st.write(f"**Pothole {i+1}:** confidence = `{conf_score:.2%}` | coordinates = `{[round(c) for c in coords]}`")

    # Clean up the temp file
    os.remove(tmp_path)

else:
    st.info("👆 Upload an image to get started.")

# ============================================
# Footer
# ============================================
st.markdown("---")
st.caption("Built with YOLO11 and Streamlit")