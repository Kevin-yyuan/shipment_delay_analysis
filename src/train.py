import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
import holidays
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

def train_model():
    """Trains the model and saves the model and encoder."""

    # Load the dataset
    df = pd.read_csv("shipment_data.csv")

    # Convert date columns to datetime objects
    df['Planned_Pickup_Date'] = pd.to_datetime(df['Planned_Pickup_Date'])
    df['Planned_Delivery_Date'] = pd.to_datetime(df['Planned_Delivery_Date'])
    df['Actual_Delivery_Date'] = pd.to_datetime(df['Actual_Delivery_Date'])

    # Create the Target Variable (Is_Late)
    df['Is_Late'] = (df['Actual_Delivery_Date'] > df['Planned_Delivery_Date']).astype(int)

    # Feature Engineering
    df['Planned_Transit_Days'] = (df['Planned_Delivery_Date'] - df['Planned_Pickup_Date']).dt.days
    df['Day_of_Week_Pickup'] = df['Planned_Pickup_Date'].dt.day_name()
    df['Month_of_Pickup'] = df['Planned_Pickup_Date'].dt.month
    df['Is_Holiday_Season'] = (df['Planned_Pickup_Date'].dt.month == 12).astype(int)
    df['Route'] = df['Origin_State'] + '-' + df['Destination_State']

    # Holiday Feature
    us_holidays = holidays.US()
    df['Is_Holiday'] = df['Planned_Pickup_Date'].apply(lambda x: 1 if x in us_holidays or (x - pd.Timedelta(days=1)) in us_holidays or (x + pd.Timedelta(days=1)) in us_holidays else 0)

    # Select features and target
    features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup', 'Total_Weight', 'Pallet_Count', 'Freight_Class', 'Distance_Miles', 'Planned_Transit_Days', 'Month_of_Pickup', 'Is_Holiday_Season', 'Is_Holiday']
    target = 'Is_Late'

    X = df[features]
    y = df[target]

    # One-hot encode categorical features
    categorical_features = ['Carrier_Name', 'Route', 'Day_of_Week_Pickup']
    encoder = OneHotEncoder(handle_unknown='ignore')
    encoder.fit(X[categorical_features])

    X_encoded = pd.DataFrame(encoder.transform(X[categorical_features]).toarray())
    X_encoded.columns = encoder.get_feature_names_out(categorical_features)
    X = X.drop(columns=categorical_features)
    X = pd.concat([X, X_encoded], axis=1)

    os.makedirs('models', exist_ok=True)

    # Save the training columns
    joblib.dump(X.columns.tolist(), 'models/training_columns.joblib')

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train a Logistic Regression model
    lr_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr_model.fit(X_train, y_train)

    # Train a Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # Evaluate on the held-out 20%, against a baseline that always says "on time"
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    metrics = {'test_rows': int(len(y_test)), 'late_rate': round(float(y.mean()), 3),
               'baseline_accuracy': round(accuracy_score(y_test, baseline.predict(X_test)), 3)}
    for name, model in (('logistic_regression', lr_model), ('random_forest', rf_model)):
        p = model.predict_proba(X_test)[:, 1]
        pred = (p > 0.5).astype(int)
        metrics[name] = {'accuracy': round(accuracy_score(y_test, pred), 3),
                         'roc_auc': round(roc_auc_score(y_test, p), 3),
                         'precision': round(precision_score(y_test, pred, zero_division=0), 3),
                         'recall': round(recall_score(y_test, pred, zero_division=0), 3)}
    print(json.dumps(metrics, indent=2))
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save the models and encoder
    joblib.dump(lr_model, 'models/logistic_regression_model.joblib')
    joblib.dump(rf_model, 'models/random_forest_model.joblib')
    joblib.dump(encoder, 'models/one_hot_encoder.joblib')

    print("Models and encoder saved successfully.")

if __name__ == "__main__":
    train_model()