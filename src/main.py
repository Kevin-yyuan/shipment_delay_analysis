
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import pandas as pd
from src.predict import predict_from_df
import io

app = FastAPI()


class Shipment(BaseModel):
    Shipment_ID: str
    Origin_City: str
    Origin_State: str
    Destination_City: str
    Destination_State: str
    Carrier_Name: str
    Customer_Name: str
    Planned_Pickup_Date: str
    Planned_Delivery_Date: str
    Total_Weight: int
    Pallet_Count: int
    Freight_Class: float
    Distance_Miles: int


@app.post("/predict")
def predict(shipment: Shipment):
    """Accepts shipment data and returns delay predictions."""
    df = pd.DataFrame([shipment.dict()])
    predictions_df = predict_from_df(df)
    return predictions_df.to_dict(orient='records')[0]


@app.post("/predict_file")
def predict_file(file: UploadFile = File(...)):
    """Accepts a CSV file of shipments and returns predictions."""
    df = pd.read_csv(io.StringIO(
        str(file.file.read(), 'utf-8')), encoding='utf-8')
    predictions_df = predict_from_df(df)
    return predictions_df.to_dict(orient='records')


@app.get("/")
def read_root():
    return {"message": "Welcome to the Shipment Delay Prediction API"}
