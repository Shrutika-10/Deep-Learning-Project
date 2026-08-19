import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# -------------------------------
# Load Model and Scaler
# -------------------------------
model = load_model(r"C:\Users\inter\OneDrive\Desktop\Shrutika\Deep Learning\Google Stock Price Using RNN & LSTM\lstm_stock_prediction.keras")
scaler = joblib.load(r"C:\Users\inter\OneDrive\Desktop\Shrutika\Deep Learning\Google Stock Price Using RNN & LSTM\scaler.pkl")

TIME_STEP = 5   # Change to 60 if your model was trained with 60 days

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Stock Price Prediction", page_icon="📈")

st.title("📈 Stock Price Prediction using LSTM")
st.write("Enter the previous stock prices to predict the next day's stock price.")

prices = []

for i in range(TIME_STEP):
    price = st.number_input(
        f"Day {i+1} Stock Price",
        min_value=0.0,
        value=100.0,
        step=0.1
    )
    prices.append(price)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Stock Price"):

    # Convert input into NumPy array
    input_data = np.array(prices).reshape(-1, 1)

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Reshape for LSTM
    input_scaled = input_scaled.reshape(1, TIME_STEP, 1)

    # Prediction
    prediction = model.predict(input_scaled)

    # Convert back to original value
    prediction = scaler.inverse_transform(prediction)

    st.write("### Previous Stock Prices")
st.write(prices)

st.metric(
    label="Predicted Next Day Stock Price",
    value=f"{prediction[0][0]:.2f}"
)