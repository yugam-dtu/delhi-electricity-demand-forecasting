import numpy as np
import pandas as pd

def engineer_features(df):
    print("Beginning feature engineering...")
    
    # Ensure Date is in datetime format
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"])
    
    # 1. Date-time features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["DayofWeek"] = df["Date"].dt.dayofweek
    df["isWeekend"] = (df["DayofWeek"] >= 5).astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    
    # 2. Trigonometric (cyclical) transformations for Period (48 blocks/day) and Month (12 months/year)
    # This represents time cyclicality (e.g. block 48 is close to block 1, December is close to January)
    df["Period_sin"] = np.sin(2 * np.pi * df["Period"] / 48.0)
    df["Period_cos"] = np.cos(2 * np.pi * df["Period"] / 48.0)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    
    # 3. Lag features (Shifted backward to represent past demand values)
    # Demand_Lag1: previous half-hour
    df["Demand_Lag1"] = df["Delhi_Demand"].shift(1)
    # Demand_Lag48: 24 hours ago (48 half-hour periods)
    df["Demand_Lag48"] = df["Delhi_Demand"].shift(48)
    # Demand_Lag336: 1 week ago (48 periods * 7 days = 336)
    df["Demand_Lag336"] = df["Delhi_Demand"].shift(336)
    
    # 4. Rolling statistics
    # Shifted by 1 period first to prevent target leakage: we can only average past demand values
    demand_shifted = df["Delhi_Demand"].shift(1)
    df["Demand_Roll24_mean"] = demand_shifted.rolling(window=24).mean()
    df["Demand_Roll48_mean"] = demand_shifted.rolling(window=48).mean()
    df["Demand_Roll48_std"] = demand_shifted.rolling(window=48).std()
    
    # 5. Drop rows with NaN values resulting from lag/rolling history (first 336 rows)
    initial_len = len(df)
    df = df.dropna().copy()
    dropped_count = initial_len - len(df)
    print(f"Feature engineering completed. Dropped {dropped_count} rows containing NaNs at the beginning of the history.")
    
    return df

if __name__ == "__main__":
    # Test feature engineering
    df = pd.read_csv("C:\\Users\\upski\\.gemini\\antigravity\\scratch\\delhi-electricity-demand\\data\\delhi_electricity_demand.csv")
    df = engineer_features(df)
    print(df.head())
