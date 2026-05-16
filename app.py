import streamlit as st
import numpy as np

from PIL import Image

from tensorflow.keras.models import load_model

from utils.labels import labels

# Load model
model = load_model(
    'model/traffic_sign_model.h5'
)

# App title
st.title(
    "Traffic Sign Recognition System"
)

st.write(
    "Upload a traffic sign image"
)

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(
        uploaded_file
    ).convert('RGB')

    # Display image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Resize
    img = image.resize((30,30))

    # Convert to array
    img = np.array(img)

    # Normalize
    img = img / 255.0

    # Add dimension
    img = np.expand_dims(
        img,
        axis=0
    )

    # Prediction
    prediction = model.predict(img)

    predicted_class = np.argmax(
        prediction
    )

    confidence = np.max(
        prediction
    )

    # Show result
    st.success(
        f"Predicted Sign: {labels[predicted_class]}"
    )

    st.info(
        f"Confidence: {confidence*100:.2f}%"
    )