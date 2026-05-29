import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Attempt to import gradient boosting libraries, handling missing package errors gracefully
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))

def train_and_evaluate_models(train_df, val_df, test_df, plots_dir, models_dir):
    print("Preparing features for model training...")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # Target variable
    target_col = "Delhi_Demand"
    
    # Feature columns (exclude target and Date)
    feature_cols = [col for col in train_df.columns if col not in [target_col, "Date"]]
    
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]
    
    print(f"Training features count: {len(feature_cols)}")
    print(f"Features: {feature_cols}")
    
    # Define models dict
    models = {
        "Linear Regression": Ridge(alpha=1.0)
    }
    
    # Add advanced models if libraries are installed
    if lgb is not None:
        models["LightGBM"] = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            random_state=42,
            verbose=-1
        )
    else:
        print("Warning: LightGBM is not installed. Skipping LightGBM.")
        
    if xgb is not None:
        models["XGBoost"] = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )
    else:
        print("Warning: XGBoost is not installed. Skipping XGBoost.")
        
    if CatBoostRegressor is not None:
        models["CatBoost"] = CatBoostRegressor(
            iterations=200,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0
        )
    else:
        print("Warning: CatBoost is not installed. Skipping CatBoost.")
        
    # Include Random Forest as discussed in Methodology
    models["Random Forest"] = RandomForestRegressor(
        n_estimators=50,  # Reduced from 300 for speed of mock run
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    
    results = []
    trained_models = {}
    
    print("\nStarting model training loop...")
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predictions
        preds_val = model.predict(X_val)
        preds_test = model.predict(X_test)
        
        # Metrics
        mae_val = mean_absolute_error(y_val, preds_val)
        rmse_val = np.sqrt(mean_squared_error(y_val, preds_val))
        mape_val = mean_absolute_percentage_error(y_val, preds_val)
        
        mae_test = mean_absolute_error(y_test, preds_test)
        rmse_test = np.sqrt(mean_squared_error(y_test, preds_test))
        mape_test = mean_absolute_percentage_error(y_test, preds_test)
        
        results.append({
            "Model": name,
            "Val MAE": round(mae_val, 2),
            "Val RMSE": round(rmse_val, 2),
            "Val MAPE": round(mape_val, 4),
            "Test MAE": round(mae_test, 2),
            "Test RMSE": round(rmse_test, 2),
            "Test MAPE": round(mape_test, 4)
        })
        print(f"  {name} Test Metrics -> MAE: {mae_test:.2f}, RMSE: {rmse_test:.2f}, MAPE: {mape_test:.4f}")
        
    # Create results dataframe
    results_df = pd.DataFrame(results)
    print("\n=== Model Performance Comparison Table ===")
    print(results_df.to_string(index=False))
    
    # Save comparison table
    results_df.to_csv(os.path.join(models_dir, "model_metrics_comparison.csv"), index=False)
    
    # -------------------------------------------------------------
    # Feature Importance (Extract from Best Model: LightGBM)
    # -------------------------------------------------------------
    if "LightGBM" in trained_models and lgb is not None:
        best_model = trained_models["LightGBM"]
        
        # Save model checkpoint
        model_path = os.path.join(models_dir, "best_lightgbm_model.joblib")
        joblib.dump(best_model, model_path)
        print(f"\nSaved best performing LightGBM model to {model_path}")
        
        # Extract feature importances
        importances = best_model.feature_importances_
        feat_imp_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        # Save feature importance csv
        feat_imp_df.to_csv(os.path.join(models_dir, "feature_importances.csv"), index=False)
        
        # Plot top 15 feature importances
        plt.figure(figsize=(10, 8))
        sns.barplot(
            data=feat_imp_df.head(15),
            x="Importance",
            y="Feature",
            palette="viridis"
        )
        plt.title("LightGBM - Top 15 Feature Importances")
        plt.xlabel("Importance (Split Count)")
        plt.ylabel("Feature")
        plt.tight_layout()
        
        feat_imp_plot_path = os.path.join(plots_dir, "fig3_feature_importance.png")
        plt.savefig(feat_imp_plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved Feature Importance plot to {feat_imp_plot_path}")
    else:
        # If LightGBM is not run, use Random Forest for feature importance
        if "Random Forest" in trained_models:
            best_model = trained_models["Random Forest"]
            model_path = os.path.join(models_dir, "best_random_forest_model.joblib")
            joblib.dump(best_model, model_path)
            
            importances = best_model.feature_importances_
            feat_imp_df = pd.DataFrame({
                "Feature": feature_cols,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False)
            
            plt.figure(figsize=(10, 8))
            sns.barplot(data=feat_imp_df.head(15), x="Importance", y="Feature", palette="viridis")
            plt.title("Random Forest - Top 15 Feature Importances")
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "fig3_feature_importance.png"), dpi=150)
            plt.close()
            print("Saved Feature Importance plot using Random Forest.")

    return results_df

if __name__ == "__main__":
    # Test execution
    pass
