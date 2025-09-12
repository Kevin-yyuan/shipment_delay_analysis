
import pandas as pd
import joblib
import argparse

def predict(data_path):
    """Loads the models and makes predictions on new data."""

    # Load the models and encoder
    lr_model = joblib.load('models/logistic_regression_model.joblib')
    rf_model = joblib.load('models/random_forest_model.joblib')
    encoder = joblib.load('models/one_hot_encoder.joblib')
    X_train_cols = joblib.load('models/training_columns.joblib')

    # Load the new data
    new_df = pd.read_csv(data_path)

    # Feature engineering for the new data
    new_df['Planned_Pickup_Date'] = pd.to_datetime(new_df['Planned_Pickup_Date'])
    new_df['Planned_Delivery_Date'] = pd.to_datetime(new_df['Planned_Delivery_Date'])
    new_df['Planned_Transit_Days'] = (new_df['Planned_Delivery_Date'] - new_df['Planned_Pickup_Date']).dt.days
    new_df['Day_of_Week_Pickup'] = new_df['Planned_Pickup_Date'].dt.day_name()
    new_df['Month_of_Pickup'] = new_df['Planned_Pickup_Date'].dt.month
    new_df['Is_Holiday_Season'] = (new_df['Planned_Pickup_Date'].dt.month == 12).astype(int)
    import holidays

# ... (imports)

def predict(data_path):
    # ... (model loading)

    # Feature engineering for the new data
    # ... (other feature engineering)
    new_df['Route'] = new_df['Origin_State'] + '-' + new_df['Destination_State']

    # Holiday Feature
    us_holidays = holidays.US()
    new_df['Is_Holiday'] = new_df['Planned_Pickup_Date'].apply(lambda x: 1 if x in us_holidays or (x - pd.Timedelta(days=1)) in us_holidays or (x + pd.Timedelta(days=1)) in us_holidays else 0)

    # Select features
    features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup', 'Total_Weight', 'Pallet_Count', 'Freight_Class', 'Distance_Miles', 'Planned_Transit_Days', 'Month_of_Pickup', 'Is_Holiday_Season', 'Is_Holiday']
    # ... (rest of the script)
    X_new = new_df[features]

    # One-hot encode categorical features
    categorical_features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup']
    X_new_encoded = pd.DataFrame(encoder.transform(X_new[categorical_features]).toarray())
    X_new_encoded.columns = encoder.get_feature_names_out(categorical_features)
    X_new = X_new.drop(columns=categorical_features)
    X_new = pd.concat([X_new, X_new_encoded], axis=1)

    # Align columns with the training data
    X_new = X_new.reindex(columns=X_train_cols, fill_value=0)

    # Make predictions
    new_df['LR_Delay_Probability'] = lr_model.predict_proba(X_new)[:, 1]
    new_df['RF_Delay_Probability'] = rf_model.predict_proba(X_new)[:, 1]

    # Save predictions to CSV
    new_df.to_csv('predictions.csv', index=False)

    print("Predictions saved to predictions.csv")
    print(new_df[['Shipment_ID', 'LR_Delay_Probability', 'RF_Delay_Probability']])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict shipment delays.')
    parser.add_argument('data_path', type=str, help='Path to the CSV file with new shipment data.')
    args = parser.parse_args()
    predict(args.data_path)
