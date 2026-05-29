import os
import numpy as np
import pandas as pd

def generate_mock_dataset(output_path, num_records=262944):
    print(f"Generating {num_records} mock electricity demand records...")
    
    # 1. Date range creation (half-hourly spacing: 48 periods per day)
    # 262944 periods of 30 mins = 131,472 hours = 5478 days = 15 years
    date_range = pd.date_range(start="2011-01-01 00:00:00", periods=num_records, freq="30min")
    
    df = pd.DataFrame()
    df["ID"] = np.arange(1, num_records + 1)
    df["Date"] = date_range.strftime("%Y-%m-%d %H:%M:%S")
    df["Period"] = (np.arange(num_records) % 48) + 1  # 1 to 48 representing half-hours
    
    # 2. Weather Descriptions mapped seasonally
    weather_options = ["Sunny", "Cloudy", "Rainy", "Haze", "Fog", "Overcast"]
    months = date_range.month
    
    weather_list = []
    for month in months:
        if month in [12, 1]:  # Winter
            probs = [0.2, 0.1, 0.05, 0.25, 0.4, 0.0]
        elif month in [6, 7, 8]:  # Monsoon
            probs = [0.1, 0.3, 0.4, 0.05, 0.0, 0.15]
        elif month in [4, 5]:  # Peak Summer
            probs = [0.6, 0.1, 0.05, 0.2, 0.0, 0.05]
        else:  # Spring / Autumn
            probs = [0.5, 0.2, 0.1, 0.15, 0.0, 0.05]
        
        weather_list.append(np.random.choice(weather_options, p=probs))
    
    df["Weather_Description"] = weather_list
    
    # 3. Holiday Flag (1 if weekend, or random holidays)
    day_of_week = date_range.dayofweek
    is_weekend = (day_of_week >= 5).astype(int)
    # Add random holidays (approx 3% of weekdays)
    random_holidays = (np.random.rand(num_records) < 0.03).astype(int)
    df["Holiday_Flag"] = np.where(is_weekend == 1, 1, random_holidays)
    
    # 4. Solar and Wind Generation & Capacity
    # Solar generation relies on periods (daylight is periods 16 to 38, i.e., 8am to 7pm)
    periods = df["Period"].values
    solar_mask = (periods >= 16) & (periods <= 38)
    
    df["Solar_Cap"] = 500.0  # Max capacity MW
    # Solar generation: daily bell curve, lower in winter/monsoon
    solar_base = np.sin((periods[solar_mask] - 16) / (38 - 16) * np.pi) * 350.0
    solar_gen = np.zeros(num_records)
    solar_gen[solar_mask] = solar_base * np.random.uniform(0.7, 1.1, size=solar_mask.sum())
    # Scale down for winter/monsoon
    for idx, month in enumerate(months):
        if solar_mask[idx]:
            if month in [12, 1]:
                solar_gen[idx] *= 0.6
            elif month in [7, 8]:
                solar_gen[idx] *= 0.5
    df["Solar_Gen"] = np.round(solar_gen, 2)
    
    df["Wind_Cap"] = 300.0  # MW
    df["Wind_Gen"] = np.round(np.random.uniform(20.0, 220.0, size=num_records) * (1 + 0.2 * np.sin(months / 12 * 2 * np.pi)), 2)
    
    # 5. Neighboring State Supplies
    df["Power_Rajasthan"] = np.round(np.random.uniform(100.0, 800.0, size=num_records), 2)
    # Power_Gujarat is Categorical in the report. Let's make it string categories: "Normal", "High", "Low", "Restricted"
    df["Power_Gujarat"] = np.random.choice(["Normal", "High", "Low", "Restricted"], size=num_records, p=[0.7, 0.15, 0.1, 0.05])
    df["Power_Punjab"] = np.round(np.random.uniform(150.0, 600.0, size=num_records), 2)
    df["Power_Haryana"] = np.round(np.random.uniform(200.0, 900.0, size=num_records), 2)
    df["Power_UP"] = np.round(np.random.uniform(300.0, 1200.0, size=num_records), 2)
    df["Power_Maharashtra"] = np.round(np.random.uniform(50.0, 400.0, size=num_records), 2)
    
    # 6. Grid Reserve, Grid Status, Pump Power
    df["Grid_Status"] = np.random.choice(["Stable", "Unstable", "Critical"], size=num_records, p=[0.85, 0.12, 0.03])
    df["Grid_Reserve"] = np.round(np.random.uniform(500.0, 1500.0, size=num_records), 2)
    df["Pump_Power"] = np.round(np.random.uniform(10.0, 100.0, size=num_records), 2)
    
    # 7. Generate Target: Delhi_Demand (MW)
    # Base load
    base_demand = 2000.0
    
    # Seasonality (peaks in summer: May-July, smaller peak in winter: Dec-Jan)
    seasonal_effect = 1000.0 * np.sin((months - 3) / 12 * 2 * np.pi) + 500.0 * np.sin((months - 9) / 12 * 4 * np.pi)
    
    # Daily profile (peaks in afternoon/early evening)
    daily_effect = 600.0 * np.sin((periods - 6) / 48 * 2 * np.pi) + 300.0 * np.sin((periods - 18) / 48 * 4 * np.pi)
    
    # Weekend effect (lower demand)
    weekend_effect = -300.0 * is_weekend
    
    # Weather effect (hot sunny days -> AC demand, cold haze -> heating demand)
    weather_effect = np.zeros(num_records)
    for idx, w in enumerate(df["Weather_Description"]):
        m = months[idx]
        if w in ["Sunny", "Haze"]:
            if m in [4, 5, 6, 7, 8]:
                weather_effect[idx] = 400.0
            elif m in [12, 1]:
                weather_effect[idx] = 100.0
        elif w == "Rainy":
            weather_effect[idx] = -150.0  # Cooling down
    
    # Combine & add noise
    noise = np.random.normal(0, 150, num_records)
    demand = base_demand + seasonal_effect + daily_effect + weekend_effect + weather_effect + noise
    
    # Enforce minimum physical demand
    demand = np.clip(demand, 800.0, 6500.0)
    df["Delhi_Demand"] = np.round(demand, 2)
    
    # Save file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Mock dataset saved to {output_path} successfully!")

if __name__ == "__main__":
    generate_mock_dataset("C:\\Users\\upski\\.gemini\\antigravity\scratch\\delhi-electricity-demand\\data\\delhi_electricity_demand.csv")
