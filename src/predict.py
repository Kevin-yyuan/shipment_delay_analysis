import pandas as pd
import joblib
import argparse
import holidays

def predict_from_df(df):
    """Loads the models and makes predictions on a DataFrame."""

    # Load the models and encoder
    lr_model = joblib.load('models/logistic_regression_model.joblib')
    rf_model = joblib.load('models/random_forest_model.joblib')
    encoder = joblib.load('models/one_hot_encoder.joblib')
    X_train_cols = joblib.load('models/training_columns.joblib')

    # Feature engineering for the new data
    df['Planned_Pickup_Date'] = pd.to_datetime(df['Planned_Pickup_Date'])
    df['Planned_Delivery_Date'] = pd.to_datetime(df['Planned_Delivery_Date'])
    df['Planned_Transit_Days'] = (df['Planned_Delivery_Date'] - df['Planned_Pickup_Date']).dt.days
    df['Day_of_Week_Pickup'] = df['Planned_Pickup_Date'].dt.day_name()
    df['Month_of_Pickup'] = df['Planned_Pickup_Date'].dt.month
    df['Is_Holiday_Season'] = (df['Planned_Pickup_Date'].dt.month == 12).astype(int)
    df['Route'] = df['Origin_State'] + '-' + df['Destination_State']

    # Holiday Feature
    us_holidays = holidays.US()
    df['Is_Holiday'] = df['Planned_Pickup_Date'].apply(lambda x: 1 if x in us_holidays or (x - pd.Timedelta(days=1)) in us_holidays or (x + pd.Timedelta(days=1)) in us_holidays else 0)

    # Select features
    features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup', 'Total_Weight', 'Pallet_Count', 'Freight_Class', 'Distance_Miles', 'Planned_Transit_Days', 'Month_of_Pickup', 'Is_Holiday_Season', 'Is_Holiday']
    X_new = df[features]

    # One-hot encode categorical features
    categorical_features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup']
    X_new_encoded = pd.DataFrame(encoder.transform(X_new[categorical_features]).toarray())
    X_new_encoded.columns = encoder.get_feature_names_out(categorical_features)
    X_new = X_new.drop(columns=categorical_features)
    X_new = pd.concat([X_new, X_new_encoded], axis=1)

    # Align columns with the training data
    X_new = X_new.reindex(columns=X_train_cols, fill_value=0)

    # Make predictions
    df['LR_Delay_Probability'] = lr_model.predict_proba(X_new)[:, 1]
    df['RF_Delay_Probability'] = rf_model.predict_proba(X_new)[:, 1]

    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict shipment delays.')
    parser.add_argument('data_path', type=str, help='Path to the CSV file with new shipment data.')
    args = parser.parse_args()

    new_df = pd.read_csv(args.data_path)
    predictions_df = predict_from_df(new_df)

    # Save predictions to CSV
    predictions_df.to_csv('predictions.csv', index=False)

    print("Predictions saved to predictions.csv")
    print(predictions_df[['Shipment_ID', 'LR_Delay_Probability', 'RF_Delay_Probability']])