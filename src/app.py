
import streamlit as st
import pandas as pd
import requests
import io

st.title("Shipment Delay Prediction")

st.header("Single Shipment Prediction")

# Input fields for single shipment prediction
with st.form(key='single_shipment_form'):
    shipment_id = st.text_input("Shipment ID (e.g., SH12345)")
    origin_city = st.text_input("Origin City (e.g., Los Angeles)")
    origin_state = st.text_input("Origin State (e.g., CA)")
    destination_city = st.text_input("Destination City (e.g., New York)")
    destination_state = st.text_input("Destination State (e.g., NY)")
    carrier_name = st.selectbox("Carrier Name", ["Carrier A", "Carrier B", "Carrier C", "Carrier D"])
    customer_name = st.text_input("Customer Name (e.g., Customer 1)")
    planned_pickup_date = st.date_input("Planned Pickup Date").strftime("%Y-%m-%d")
    planned_delivery_date = st.date_input("Planned Delivery Date").strftime("%Y-%m-%d")
    total_weight = st.number_input("Total Weight (e.g., 5000)", 1000, 20000)
    pallet_count = st.number_input("Pallet Count (e.g., 5)", 1, 20)
    freight_class = st.number_input("Freight Class (e.g., 60.0)", 50.0, 500.0)
    distance_miles = st.number_input("Distance (Miles) (e.g., 2800)", 100, 3000)

    submit_button = st.form_submit_button(label='Predict Delay')

if submit_button:
    shipment_data = {
        "Shipment_ID": shipment_id,
        "Origin_City": origin_city,
        "Origin_State": origin_state,
        "Destination_City": destination_city,
        "Destination_State": destination_state,
        "Carrier_Name": carrier_name,
        "Customer_Name": customer_name,
        "Planned_Pickup_Date": planned_pickup_date,
        "Planned_Delivery_Date": planned_delivery_date,
        "Total_Weight": total_weight,
        "Pallet_Count": pallet_count,
        "Freight_Class": freight_class,
        "Distance_Miles": distance_miles
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=shipment_data)
        response.raise_for_status()  # Raise an exception for bad status codes
        prediction = response.json()

        st.subheader("Prediction Results")
        st.write(f"**Logistic Regression Delay Probability:** {prediction['LR_Delay_Probability']:.2f}")
        st.write(f"**Random Forest Delay Probability:** {prediction['RF_Delay_Probability']:.2f}")

    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to the API. Please ensure the FastAPI server is running. Error: {e}")

st.header("Batch Prediction from File")

with st.form(key='batch_prediction_form'):
    uploaded_file = st.file_uploader("Upload a CSV file of shipments", type=["csv"])
    batch_submit_button = st.form_submit_button(label='Predict Delay')

if batch_submit_button and uploaded_file is not None:
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
        response = requests.post("http://127.0.0.1:8000/predict_file", files=files)
        response.raise_for_status()

        predictions = response.json()
        predictions_df = pd.DataFrame(predictions)

        st.subheader("File Predictions")
        st.dataframe(predictions_df)

        # Convert DataFrame to CSV for download
        csv = predictions_df.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="Download Predictions as CSV",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv",
        )

    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to the API. Please ensure the FastAPI server is running. Error: {e}")
    except Exception as e:
        st.error(f"An error occurred: {e}")
