
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("resnet18_model.keras")

model = load_model()

st.title("🐱 Cat vs Dog Classifier")
st.write("Upload an image to identify whether it is a cat or dog.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image")

    if st.button("Predict"):

        resized_image = image.resize((224, 224))

        image_array = np.array(resized_image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)[0][0]

        if prediction >= 0.5:
            label = "Dog 🐶"
            confidence = prediction * 100
        else:
            label = "Cat 🐱"
            confidence = (1 - prediction) * 100

        st.success(f"Prediction: {label}")
        st.metric("Confidence Score", f"{confidence:.2f}%")
