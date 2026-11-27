import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Seeds, so every run writes the same files.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# The planted delay signal (log-odds of arriving late). Long hauls, December
# pickups, tight transit plans and some carriers are late more often.
CARRIER_EFFECT = {"Carrier A": -0.6, "Carrier B": 0.0, "Carrier C": 0.5, "Carrier D": 1.0}

def late_probability(distance, carrier, month, transit_days):
    logit = (-1.3 + 0.0007 * (distance - 1500) + CARRIER_EFFECT[carrier]
             + (0.9 if month == 12 else 0.0) + (0.7 if transit_days <= 2 else 0.0))
    return 1 / (1 + np.exp(-logit))

# Configuration
NUM_HISTORICAL_ROWS = 1000
NUM_UPCOMING_ROWS = 50
CITIES = {
    "CA": ["Los Angeles", "San Francisco", "San Diego"],
    "TX": ["Houston", "Dallas", "Austin"],
    "NY": ["New York", "Buffalo", "Rochester"],
    "FL": ["Miami", "Orlando", "Tampa"],
    "IL": ["Chicago", "Aurora", "Naperville"],
    "WA": ["Seattle", "Tacoma", "Spokane"]
}
STATES = list(CITIES.keys())
CARRIERS = ["Carrier A", "Carrier B", "Carrier C", "Carrier D"]
CUSTOMERS = [f"Customer {i}" for i in range(1, 21)]
FREIGHT_CLASSES = [50, 55, 60, 65, 70, 77.5, 85, 92.5, 100, 110, 125, 150, 175, 200, 250, 300, 400, 500]

def generate_historical_data():
    """Generates a DataFrame of historical shipment data."""
    data = {
        "Shipment_ID": [f"SH{1000 + i}" for i in range(NUM_HISTORICAL_ROWS)],
        "Origin_State": [random.choice(STATES) for _ in range(NUM_HISTORICAL_ROWS)],
        "Destination_State": [random.choice(STATES) for _ in range(NUM_HISTORICAL_ROWS)],
        "Carrier_Name": [random.choice(CARRIERS) for _ in range(NUM_HISTORICAL_ROWS)],
        "Customer_Name": [random.choice(CUSTOMERS) for _ in range(NUM_HISTORICAL_ROWS)],
        "Total_Weight": np.random.randint(1000, 20000, size=NUM_HISTORICAL_ROWS),
        "Pallet_Count": np.random.randint(1, 20, size=NUM_HISTORICAL_ROWS),
        "Freight_Class": [random.choice(FREIGHT_CLASSES) for _ in range(NUM_HISTORICAL_ROWS)],
        "Distance_Miles": np.random.randint(100, 3000, size=NUM_HISTORICAL_ROWS),
    }

    data["Origin_City"] = [random.choice(CITIES[state]) for state in data["Origin_State"]]
    data["Destination_City"] = [random.choice(CITIES[state]) for state in data["Destination_State"]]

    start_date = datetime(2023, 1, 1)
    planned_pickup_dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(NUM_HISTORICAL_ROWS)]
    data["Planned_Pickup_Date"] = [d.strftime("%Y-%m-%d") for d in planned_pickup_dates]

    planned_transit_days = [random.randint(1, 10) for _ in range(NUM_HISTORICAL_ROWS)]
    planned_delivery_dates = [planned_pickup_dates[i] + timedelta(days=planned_transit_days[i]) for i in range(NUM_HISTORICAL_ROWS)]
    data["Planned_Delivery_Date"] = [d.strftime("%Y-%m-%d") for d in planned_delivery_dates]

    actual_delivery_dates = []
    for i in range(NUM_HISTORICAL_ROWS):
        p_late = late_probability(data["Distance_Miles"][i], data["Carrier_Name"][i],
                                  planned_pickup_dates[i].month, planned_transit_days[i])
        if random.random() < p_late:
            delay = timedelta(days=random.choice([1, 1, 2, 3]))
        else:
            delay = timedelta(days=random.choice([0, 0, 0, -1]))
        actual_delivery_dates.append(planned_delivery_dates[i] + delay)
    data["Actual_Delivery_Date"] = [d.strftime("%Y-%m-%d") for d in actual_delivery_dates]

    return pd.DataFrame(data)

def generate_upcoming_data():
    """Generates a DataFrame of upcoming shipment data."""
    data = {
        "Shipment_ID": [f"SH{2000 + i}" for i in range(NUM_UPCOMING_ROWS)],
        "Origin_State": [random.choice(STATES) for _ in range(NUM_UPCOMING_ROWS)],
        "Destination_State": [random.choice(STATES) for _ in range(NUM_UPCOMING_ROWS)],
        "Carrier_Name": [random.choice(CARRIERS) for _ in range(NUM_UPCOMING_ROWS)],
        "Customer_Name": [random.choice(CUSTOMERS) for _ in range(NUM_UPCOMING_ROWS)],
        "Total_Weight": np.random.randint(1000, 20000, size=NUM_UPCOMING_ROWS),
        "Pallet_Count": np.random.randint(1, 20, size=NUM_UPCOMING_ROWS),
        "Freight_Class": [random.choice(FREIGHT_CLASSES) for _ in range(NUM_UPCOMING_ROWS)],
        "Distance_Miles": np.random.randint(100, 3000, size=NUM_UPCOMING_ROWS),
    }

    data["Origin_City"] = [random.choice(CITIES[state]) for state in data["Origin_State"]]
    data["Destination_City"] = [random.choice(CITIES[state]) for state in data["Destination_State"]]

    start_date = datetime.now() + timedelta(days=1)
    planned_pickup_dates = [start_date + timedelta(days=random.randint(0, 30)) for _ in range(NUM_UPCOMING_ROWS)]
    data["Planned_Pickup_Date"] = [d.strftime("%Y-%m-%d") for d in planned_pickup_dates]

    planned_transit_days = [random.randint(1, 10) for _ in range(NUM_UPCOMING_ROWS)]
    data["Planned_Delivery_Date"] = [(planned_pickup_dates[i] + timedelta(days=planned_transit_days[i])).strftime("%Y-%m-%d") for i in range(NUM_UPCOMING_ROWS)]

    return pd.DataFrame(data)

if __name__ == "__main__":
    historical_df = generate_historical_data()
    historical_df.to_csv("shipment_data.csv", index=False)
    print("Sample dataset 'shipment_data.csv' created successfully.")

    upcoming_df = generate_upcoming_data()
    upcoming_df.to_csv("upcoming_shipments.csv", index=False)
    print("Sample dataset 'upcoming_shipments.csv' created successfully.")