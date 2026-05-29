import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(file_path):
    print(f"Loading raw data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # 1. Drop the ID column as it has no relation to the target
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
        print("Dropped 'ID' column.")
    
    # 2. Label Encoding for categorical features
    # From Table 2 and description, categorical columns are Weather_Description, Grid_Status, and Power_Gujarat
    categorical_cols = ["Weather_Description", "Grid_Status", "Power_Gujarat"]
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            print(f"Encoding categorical column: '{col}'...")
            le = LabelEncoder()
            # Fit on the entire dataset to handle all classes
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            
    return df, label_encoders

def split_data(df):
    # Sequential splitting to prevent temporal data leakage (70/15/15 chronological split)
    total_len = len(df)
    train_end = int(total_len * 0.70)
    val_end = int(total_len * 0.85)
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    print(f"Dataset split sequentially:")
    print(f"  Train set:      {len(train_df)} rows ({train_df['Date'].min()} to {train_df['Date'].max()})")
    print(f"  Validation set: {len(val_df)} rows ({val_df['Date'].min()} to {val_df['Date'].max()})")
    print(f"  Test set:       {len(test_df)} rows ({test_df['Date'].min()} to {test_df['Date'].max()})")
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    # Test execution
    df, encoders = load_and_clean_data("C:\\Users\\upski\\.gemini\\antigravity\\scratch\\delhi-electricity-demand\\data\\delhi_electricity_demand.csv")
    train, val, test = split_data(df)
