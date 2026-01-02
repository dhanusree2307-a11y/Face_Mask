# Project 2: Face Mask Detection - Web App
# File: app.py

import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2

# Page Configuration
st.set_page_config(page_title="Face Mask Detector", page_icon="😷", layout="centered")

# Title
st.title("😷 Face Mask Detection System")
st.markdown("### Upload an image to detect if person is wearing a mask")
st.markdown("---")

# Load Model
@st.cache_resource
def load_model():
    try:
        model = keras.models.load_model('face_mask_detector.h5')
        return model
    except:
        return None

model = load_model()

if model is None:
    st.error("⚠️ Model not found! Please train the model first by running 'train_model.py'")
    st.info("""
    **Steps to train the model:**
    1. Download Face Mask Dataset from Kaggle
    2. Place it in the 'dataset' folder
    3. Run: `python train_model.py`
    4. Come back and run this app
    """)
else:
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_container_width=True)
        
        # Preprocess image
        img_array = np.array(image.resize((224, 224)))
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict button
        if st.button("🔍 Detect Mask", type="primary"):
            with st.spinner("Analyzing..."):
                # Make prediction
                prediction = model.predict(img_array)[0][0]
                
                # Display result
                if prediction > 0.5:
                    st.success("### ✅ Mask Detected!")
                    st.metric("Confidence", f"{prediction*100:.2f}%")
                    st.balloons()
                else:
                    st.error("### ❌ No Mask Detected!")
                    st.metric("Confidence", f"{(1-prediction)*100:.2f}%")
                    st.warning("Please wear a mask for safety!")

# Instructions
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. Click 'Browse files' to upload an image
    2. The image should contain a person's face
    3. Click 'Detect Mask' to get the prediction
    4. The model will tell you if the person is wearing a mask or not
    """)

# Footer
st.markdown("---")
st.markdown("**Project 2: Computer Vision - Image Classification** | PEP DSA Program")