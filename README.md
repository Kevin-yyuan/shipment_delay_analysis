# Predictive Shipment Delay Analysis

This project aims to predict whether a shipment will be delayed based on historical shipment data. The analysis is performed in a Jupyter Notebook (`Shipment_Analysis.ipynb`) and the prediction logic is exposed via a FastAPI application.

## Business Value

- **Proactive Customer Service**: Notify customers of potential delays in advance.
- **Improved Resource Planning**: Allocate resources more effectively to mitigate predicted delays.
- **Performance Tracking**: Identify carriers, routes, or warehouses that consistently contribute to delays.

## Files

- `generate_dataset.py`: A Python script to generate the initial sample dataset (`shipment_data.csv`).
- `Shipment_Analysis.ipynb`: A Jupyter Notebook containing the complete analysis, from data preparation to prediction and visualization.
- `src/train.py`: A script to train the machine learning models.
- `src/predict.py`: A script that contains the prediction logic.
- `src/main.py`: A FastAPI application that exposes the prediction logic via a web API.
- `models/`: A directory where the trained models are stored.
- `requirements.txt`: A file listing the Python dependencies for this project.
- `.gitignore`: A file specifying which files and directories to ignore in version control.

## How to Run

1.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

2.  **Generate the dataset:**

    ```bash
    python generate_dataset.py
    ```

3.  **Train the models:**

    ```bash
    python src/train.py
    ```

4.  **Run the API:**

    ```bash
    uvicorn src.main:app --reload
    ```

5.  **Run the UI:**

    In a new terminal, run:
    ```bash
    streamlit run src/app.py
    ```

## API Usage

Once the API is running, you can interact with it in two ways:

### 1. Interactive API Docs

FastAPI provides interactive documentation. Open your web browser and go to:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

You can use this interface to send test requests to the `/predict` endpoint.

### 2. Using `curl`

You can also send a POST request from your terminal. Here is an example for a single prediction:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{
  "Shipment_ID": "SH9999",
  "Origin_City": "Los Angeles",
  "Origin_State": "CA",
  "Destination_City": "New York",
  "Destination_State": "NY",
  "Carrier_Name": "Carrier A",
  "Customer_Name": "Customer 1",
  "Planned_Pickup_Date": "2024-01-15",
  "Planned_Delivery_Date": "2024-01-20",
  "Total_Weight": 5000,
  "Pallet_Count": 5,
  "Freight_Class": 60,
  "Distance_Miles": 2800
}'
```

And here is an example for uploading a file:

```bash
curl -X POST "http://127.0.0.1:8000/predict_file" -H "Content-Type: multipart/form-data" -F "file=@upcoming_shipments_predictions.csv"
```
