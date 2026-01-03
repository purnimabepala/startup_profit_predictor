import streamlit as st
import pandas as pd
import joblib

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Startup Profit Predictor",
    page_icon="💰",
    layout="centered"
)

# ------------------ BACKGROUND IMAGE (ONLINE LINK) ------------------
background_image_url = "https://images.unsplash.com/photo-1520607162513-77705c0f0d4a"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("{background_image_url}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ LOAD MODEL & SCALER ------------------
try:
    model = joblib.load("startup_profit_model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    st.error("❌ Model or Scaler file not found!")
    st.stop()

# ------------------ TITLE ------------------
st.markdown(
    """
    <h1 style='text-align:center; color:Black;'>🚀 Startup Profit Prediction</h1>
    <p style='text-align:center; color:Black;'>Machine Learning Regression Project</p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# ------------------ INPUT FORM ------------------
with st.form("prediction_form"):
    rd = st.number_input("R&D Spend", min_value=0.0, step=1000.0)
    admin = st.number_input("Administration Cost", min_value=0.0, step=1000.0)
    marketing = st.number_input("Marketing Spend", min_value=0.0, step=1000.0)

    state = st.selectbox("State", ["Florida", "New York", "California"])

    submit = st.form_submit_button("💡 Predict Profit")

# ------------------ PREDICTION ------------------
if submit:
    state_florida = 1 if state == "Florida" else 0
    state_newyork = 1 if state == "New York" else 0

    input_data = pd.DataFrame({
        "R&D Spend": [rd],
        "Administration": [admin],
        "Marketing Spend": [marketing],
        "State_Florida": [state_florida],
        "State_New York": [state_newyork]
    })

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]

    # ------------------ RESULT CARD ------------------
    st.markdown(
        f"""
        <div style='
            background: rgba(0,0,0,0.75);
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            color: #00ff00;
            font-size: 28px;
            font-weight: bold;
            '>
            💰 Predicted Profit <br><br>
            ₹ {prediction:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------ SUCCESS SOUND (ONLINE LINK) ------------------
    success_sound_url = "https://www.soundjay.com/buttons/sounds/button-3.mp3"
    st.audio(success_sound_url, autoplay=True)

    # ------------------ CONFETTI EFFECT ------------------
    st.markdown(
        """
        <script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.6.0/dist/confetti.browser.min.js"></script>
        <script>
            confetti({
                particleCount: 200,
                spread: 100,
                origin: { y: 0.6 },
                colors: ['#00ff00'] 
            });
        </script>
        """,
        unsafe_allow_html=True
    )
 