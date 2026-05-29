import os
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df, output_dir):
    print("Performing Exploratory Data Analysis...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set premium plotting style
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 16
    })
    
    # Custom color palette
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    
    # -------------------------------------------------------------
    # Figure 1: Demand Distribution and Daily Profile
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot A: Demand Distribution
    sns.histplot(df["Delhi_Demand"], kde=True, ax=axes[0], color="#2b5c8f", bins=50)
    axes[0].set_title("Delhi Electricity Demand Distribution")
    axes[0].set_xlabel("Demand (MW)")
    axes[0].set_ylabel("Count")
    
    # Plot B: Daily Demand Profile (Average demand per Period)
    period_avg = df.groupby("Period")["Delhi_Demand"].mean().reset_index()
    sns.lineplot(data=period_avg, x="Period", y="Delhi_Demand", ax=axes[1], color="#e05a47", linewidth=2.5)
    axes[1].set_title("Average Daily Electricity Demand Profile")
    axes[1].set_xlabel("Period (Half-hourly blocks: 1 to 48)")
    axes[1].set_ylabel("Average Demand (MW)")
    axes[1].set_xlim(1, 48)
    
    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "fig1_eda_demand_profile.png")
    plt.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 1 to {fig1_path}")
    
    # -------------------------------------------------------------
    # Figure 2: Seasonal and Day of Week Patterns
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot A: Monthly Average Demand (Seasonal effect)
    month_avg = df.groupby("Month")["Delhi_Demand"].mean().reset_index()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    sns.barplot(data=month_avg, x="Month", y="Delhi_Demand", ax=axes[0], palette="Blues_d")
    axes[0].set_title("Monthly Average Electricity Demand (Seasonal Peaks)")
    axes[0].set_xlabel("Month")
    axes[0].set_xticklabels(month_names)
    axes[0].set_ylabel("Average Demand (MW)")
    
    # Plot B: Day of Week Average Demand (Weekday vs Weekend)
    day_avg = df.groupby("DayofWeek")["Delhi_Demand"].mean().reset_index()
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sns.barplot(data=day_avg, x="DayofWeek", y="Delhi_Demand", ax=axes[1], palette="Oranges_d")
    axes[1].set_title("Average Electricity Demand by Day of the Week")
    axes[1].set_xlabel("Day of the Week")
    axes[1].set_xticklabels(day_names)
    axes[1].set_ylabel("Average Demand (MW)")
    
    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "fig2_eda_seasonal_patterns.png")
    plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 2 to {fig2_path}")

if __name__ == "__main__":
    import pandas as pd
    # Test execution
    df = pd.read_csv("C:\\Users\\upski\\.gemini\\antigravity\\scratch\\delhi-electricity-demand\\data\\delhi_electricity_demand.csv")
    from feature_engineering import engineer_features
    df = engineer_features(df)
    perform_eda(df, "C:\\Users\\upski\\.gemini\\antigravity\\scratch\\delhi-electricity-demand\\plots")
