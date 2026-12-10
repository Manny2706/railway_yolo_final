import os
import io

import requests
import streamlit as st
from PIL import Image


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


# --------------------------------------------------
# Page
# --------------------------------------------------

st.set_page_config(
    page_title="Railway Fault Detection",
    page_icon="🚆",
    layout="wide",
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("🚆 Railway Track Fault Detection")

st.markdown(
    """
    Upload a railway track image and the YOLO model will
    detect **Squats** and **Cracks**.
    """
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
)

st.sidebar.info(
    """
    Model:
    YOLO

    Classes:
    • Squats
    • cracks
    """
)


# --------------------------------------------------
# Upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Railway Track Image",
    type=["jpg", "jpeg", "png", "webp"],
)


if uploaded_file:

    image_bytes = uploaded_file.getvalue()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")


    # --------------------------------------------------
    # Original image
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Original Image")

        st.image(
            image,
            use_container_width=True
        )


    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    with st.spinner("Detecting faults..."):

        try:

            response = requests.post(
                f"{API_URL}/predict",
                files={
                    "file": (
                        uploaded_file.name,
                        image_bytes,
                        uploaded_file.type
                    )
                },
                timeout=120,
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Start the backend first."
            )

            st.stop()


    if response.status_code != 200:

        st.error(
            f"API Error: {response.text}"
        )

        st.stop()


    data = response.json()


    # --------------------------------------------------
    # Annotated image
    # --------------------------------------------------

    with col2:

        st.subheader("Detection Result")

        image_response = requests.post(
            f"{API_URL}/predict/image",
            files={
                "file": (
                    uploaded_file.name,
                    image_bytes,
                    uploaded_file.type
                )
            },
            timeout=120,
        )

        if image_response.status_code == 200:

            annotated_image = Image.open(
                io.BytesIO(image_response.content)
            )

            st.image(
                annotated_image,
                use_container_width=True
            )

        else:

            st.error("Could not generate annotated image.")


    # --------------------------------------------------
    # Statistics
    # --------------------------------------------------

    st.divider()

    st.subheader("Detection Summary")


    detections = data["detections"]


    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Detections",
            len(detections)
        )


    squats = sum(
        1
        for d in detections
        if d["class_name"] == "Squats"
    )

    cracks = sum(
        1
        for d in detections
        if d["class_name"] == "cracks"
    )


    with col2:

        st.metric(
            "Squats",
            squats
        )


    with col3:

        st.metric(
            "Cracks",
            cracks
        )


    # --------------------------------------------------
    # Detection table
    # --------------------------------------------------

    if detections:

        st.subheader("Detected Faults")

        table_data = []

        for i, detection in enumerate(detections, 1):

            table_data.append({
                "Detection": i,
                "Class": detection["class_name"],
                "Confidence": (
                    f"{detection['confidence'] * 100:.2f}%"
                ),
                "X1": detection["bbox"]["x1"],
                "Y1": detection["bbox"]["y1"],
                "X2": detection["bbox"]["x2"],
                "Y2": detection["bbox"]["y2"],
            })

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.success(
            "No railway track faults detected."
        )