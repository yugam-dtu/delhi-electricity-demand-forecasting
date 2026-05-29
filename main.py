import os
import argparse

# Import pipeline steps
from src.generate_mock_data import generate_mock_dataset
from src.data_preprocessing import load_and_clean_data, split_data
from src.feature_engineering import engineer_features
from src.eda import perform_eda
from src.model_training import train_and_evaluate_models

def main():
    parser = argparse.ArgumentParser(description="Delhi Electricity Demand Prediction Pipeline")
    parser.add_argument("--data_path", type=str, default="data/delhi_electricity_demand.csv", help="Path to raw dataset CSV")
    parser.add_argument("--num_records", type=int, default=262944, help="Number of records to generate if data is missing")
    parser.add_argument("--plots_dir", type=str, default="plots", help="Directory to save EDA and analysis plots")
    parser.add_argument("--models_dir", type=str, default="models", help="Directory to save trained models and metrics")
    args = parser.parse_args()
    
    # 1. Handle missing data by generating mock dataset
    if not os.path.exists(args.data_path):
        print(f"Dataset not found at {args.data_path}.")
        generate_mock_dataset(args.data_path, num_records=args.num_records)
    else:
        print(f"Found existing dataset at {args.data_path}.")
        
    # 2. Preprocess & Clean Data
    df, label_encoders = load_and_clean_data(args.data_path)
    
    # 3. Feature Engineering (Done on full dataset to preserve continuity for lags)
    df_engineered = engineer_features(df)
    
    # 4. Exploratory Data Analysis (Save plots)
    perform_eda(df_engineered, args.plots_dir)
    
    # 5. Chronological Train-Val-Test Split
    train_df, val_df, test_df = split_data(df_engineered)
    
    # 6. Train and Evaluate Models
    metrics_df = train_and_evaluate_models(
        train_df, 
        val_df, 
        test_df, 
        args.plots_dir, 
        args.models_dir
    )
    
    print("\n=======================================================")
    print("Delhi Electricity Demand prediction pipeline complete!")
    print("=======================================================")

if __name__ == "__main__":
    main()
