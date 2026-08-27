import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -----------------------------
# Configuration
# -----------------------------
IMG_HEIGHT = 224
IMG_WIDTH = 224

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fruit_classification.keras")


model = load_model()

# -----------------------------
# UI
# -----------------------------
st.title("🍎 Fruit Rotten Detection")

st.write("Upload a fruit image to check whether it is rotten or not.")

uploaded_file = st.file_uploader(
    "Upload Fruit Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Load image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fruit",
        width=400
    )

    # -----------------------------
    # Preprocessing
    # -----------------------------
    image_resized = image.resize((IMG_WIDTH, IMG_HEIGHT))

    image_array = np.array(image_resized)

    # Same normalization used during training
    image_array = image_array.astype(np.float32) / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Shape:
    # (1, 224, 224, 3)

    # -----------------------------
    # Prediction
    # -----------------------------
    if st.button("🔍 Check Fruit"):

        prediction = model.predict(
            image_array,
            verbose=0
        )

        probability = float(prediction[0][0])

        # -----------------------------
        # Binary classification
        # -----------------------------
        if probability >= 0.5:
            result = "🍂 Rotten"
            confidence = probability
        else:
            result = "🍎 Not Rotten"
            confidence = 1 - probability

        st.subheader(result)

        st.write(
            f"Confidence: **{confidence * 100:.2f}%**"
        )

        st.progress(confidence)