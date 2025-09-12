
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Configuration
NUM_ROWS = 1000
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

# Generate data
data = {
    "Shipment_ID": [f"SH{1000 + i}" for i in range(NUM_ROWS)],
    "Origin_State": [random.choice(STATES) for _ in range(NUM_ROWS)],
    "Destination_State": [random.choice(STATES) for _ in range(NUM_ROWS)],
    "Carrier_Name": [random.choice(CARRIERS) for _ in range(NUM_ROWS)],
    "Customer_Name": [random.choice(CUSTOMERS) for _ in range(NUM_ROWS)],
    "Total_Weight": np.random.randint(1000, 20000, size=NUM_ROWS),
    "Pallet_Count": np.random.randint(1, 20, size=NUM_ROWS),
    "Freight_Class": [random.choice(FREIGHT_CLASSES) for _ in range(NUM_ROWS)],
    "Distance_Miles": np.random.randint(100, 3000, size=NUM_ROWS),
}

# Add cities based on states
data["Origin_City"] = [random.choice(CITIES[state]) for state in data["Origin_State"]]
data["Destination_City"] = [random.choice(CITIES[state]) for state in data["Destination_State"]]


# Generate dates
start_date = datetime(2023, 1, 1)
planned_pickup_dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(NUM_ROWS)]
data["Planned_Pickup_Date"] = [d.strftime("%Y-%m-%d") for d in planned_pickup_dates]

planned_transit_days = [random.randint(1, 10) for _ in range(NUM_ROWS)]
planned_delivery_dates = [planned_pickup_dates[i] + timedelta(days=planned_transit_days[i]) for i in range(NUM_ROWS)]
data["Planned_Delivery_Date"] = [d.strftime("%Y-%m-%d") for d in planned_delivery_dates]

# Introduce delays for some shipments
actual_delivery_dates = []
for i in range(NUM_ROWS):
    delay = timedelta(days=random.choice([0, 0, 0, 1, 2, 3, -1])) # 3/7 chance of delay, 1/7 chance of early
    actual_delivery_dates.append(planned_delivery_dates[i] + delay)
data["Actual_Delivery_Date"] = [d.strftime("%Y-%m-%d") for d in actual_delivery_dates]


# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv("shipment_data.csv", index=False)

print("Sample dataset 'shipment_data.csv' created successfully.")
