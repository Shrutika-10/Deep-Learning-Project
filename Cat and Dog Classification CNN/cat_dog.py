import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load Model
model = load_model(r"C:\Users\inter\OneDrive\Desktop\Shrutika\Deep Learning\Cat and Dog Classification CNN\cat_dog_cnn_model.keras")

# Title
st.title("🐱 Cat vs 🐶 Dog Classifier")

st.write("Upload an image to predict whether it is a Cat or Dog.")

# Upload Image
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    img = Image.open(uploaded_file)

    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Prediction
    prediction = model.predict(img_array)

    probability = prediction[0][0]

    # Prediction Result
    if probability > 0.5:
        st.success("Prediction: 🐶 Dog")
        st.write(f"Confidence: {probability*100:.2f}%")
    else:
        st.success("Prediction: 🐱 Cat")
        st.write(f"Confidence: {(1-probability)*100:.2f}%")