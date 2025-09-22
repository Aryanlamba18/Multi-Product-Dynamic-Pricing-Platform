import pandas as pd
import numpy as np

# Parameters
products = ["P1", "P2", "P3"]
dates = pd.date_range(start="2025-01-01", periods=180)
data = []

for p in products:
    base_sales = np.random.randint(500, 2000)  # base daily demand
    for d in dates:
        # Add daily fluctuation
        sales = base_sales + np.random.randint(-50, 50)
        data.append([d.strftime("%Y-%m-%d"), p, max(0, sales)])

# Create DataFrame
df = pd.DataFrame(data, columns=["date", "product", "sales"])

# Save CSV
df.to_csv("data/simulated_sales.csv", index=False)
print("Simulated sales data saved to data/simulated_sales.csv")
