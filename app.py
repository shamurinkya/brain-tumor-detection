import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

model = load_model("brain_tumor_model.h5")

st.markdown(
    """
    <hi style='text-align: center; color: #4CAF50,'>
    🧠 Brain Tumor Detection System
    </h1>
    <p style ='text-align: center; font-size:18px;'>
    Upload an MRI scan image to detect the tumor type
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.header("About")
st.sidebar.info(
    """
    This AI system detects:
    - Glioma
    - Meningioma
    - Pituitary Tumor
    - No Tumor

    Built using TensorFlow & Streamlit.
    """
)

uploaded_file = st.file_uploader("📤Upload an MRI image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

   st.image(
       uploaded_file,
       caption="Uploaded MRI Image",
       use_container_width=True
   )

   img = image.load_img(uploaded_file, target_size=(150,150))
   img_array = image.img_to_array(img)
   img_array = np.expand_dims(img_array, axis=0)
   img_array = img_array / 255.0

   prediction = model.predict(img_array)

   classes = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
   result = classes[np.argmax(prediction)]

   confidance = np.max(prediction) * 100

   st.success("Prediction Complited ✅")


   st.markdown(
       f"""
       <div style='padding:20px;
                   border-radius:10px;
                   background-color:#f0f2f6;
                   text-align:center;'>
            <h2>Prediction: {result}<//h2>
            <h3>Confidance: {confidance:.2f}%</h3>
       </div>
       """,
       unsafe_allow_html=True
    )

st.markdown("---")
st.markdown(
    "<p  style='text-align:center;'>Developed with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)