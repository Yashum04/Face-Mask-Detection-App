import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model('mask_model.h5')

st.title('😷 Face Mask Detection')

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, width='stretch')

    img = image.resize((128,128))
    img = np.array(img)

    if img.shape[-1] != 3:
        img = np.stack((img,)*3, axis=-1)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        st.error('❌ No Mask Detected')
    else:
        st.success('✅ Mask Detected')