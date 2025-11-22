import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os

# -----------------------------
# 1. Load data
# -----------------------------

def load_data(csv_path: str) -> pd.DataFrame:
    """Load city-level data from CSV."""
    df = pd.read_csv(csv_path)
    return df


# -----------------------------
# 2. Preprocessing & scaling
# -----------------------------

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize numeric variables and create
    direction-adjusted versions for THI.
    """

    # Copy to avoid modifying original
    df = df.copy()

    # Select numeric columns to scale
    numeric_cols = [
        "tourist_rating",
        "hotel_price_usd",
        "safety_index",
        "pm25",
        "transit_score",
        "green_space_pct",
    ]

    # Drop rows with missing required values (simple choice)
    df = df.dropna(subset=numeric_cols)

    # Scale using MinMaxScaler
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # Adjust direction:
    #  - Good when higher: tourist_rating, safety_index, transit_score, green_space_pct
    #  - Good when lower: hotel_price_usd, pm25
    df_scaled["price_good"] = 1 - df_scaled["hotel_price_usd"]  # cheaper is better
    df_scaled["pm25_good"] = 1 - df_scaled["pm25"]              # cleaner air is better

    return df_scaled


# -----------------------------
# 3. THI (Traveler Happiness Index)
# -----------------------------

def compute_thi(df_scaled: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Traveler Happiness Index (THI) as a
    weighted sum of normalized variables.
    """

    df = df_scaled.copy()

    # Initial equal weights
    w_tourist = 1.0
    w_safety = 1.0
    w_transit = 1.0
    w_green = 1.0
    w_price = 1.0
    w_pm25 = 1.0

    # Weighted sum
    df["THI"] = (
                        w_tourist * df["tourist_rating"]
                        + w_safety * df["safety_index"]
                        + w_transit * df["transit_score"]
                        + w_green * df["green_space_pct"]
                        + w_price * df["price_good"]
                        + w_pm25 * df["pm25_good"]
                ) / (w_tourist + w_safety + w_transit + w_green + w_price + w_pm25)

    return df


# -----------------------------
# 4. Correlation analysis
# -----------------------------

def show_correlation(df: pd.DataFrame, out_dir: str):
    """
    Plot correlation matrix of main variables.
    """
    cols_for_corr = [
        "tourist_rating",
        "hotel_price_usd",
        "safety_index",
        "pm25",
        "transit_score",
        "green_space_pct",
        "THI",
    ]

    corr = df[cols_for_corr].corr()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    plt.colorbar(im)
    plt.xticks(range(len(cols_for_corr)), cols_for_corr, rotation=45, ha="right")
    plt.yticks(range(len(cols_for_corr)), cols_for_corr)
    plt.title("Correlation matrix")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "correlation_matrix.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[INFO] Correlation matrix saved to {out_path}")


# -----------------------------
# 5. Ranking & bar chart
# -----------------------------

def plot_thi_ranking(df: pd.DataFrame, out_dir: str):
    """
    Plot THI ranking of cities.
    """
    df_sorted = df.sort_values("THI", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.bar(df_sorted["city"], df_sorted["THI"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("THI (Traveler Happiness Index)")
    plt.title("Cities ranked by THI")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "thi_ranking.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[INFO] THI ranking plot saved to {out_path}")


# -----------------------------
# 6. Simple regression (optional)
# -----------------------------

def simple_regression(df: pd.DataFrame):
    """
    Very simple regression:
    try to see how THI relates to tourist_rating and safety_index.
    (For the report, you mainly need R^2 and general trend.)
    """
    from sklearn.linear_model import LinearRegression

    X = df[["tourist_rating", "safety_index"]]
    y = df["THI"]

    model = LinearRegression()
    model.fit(X, y)

    r2 = model.score(X, y)
    print(f"[INFO] Simple regression R^2 (THI ~ tourist_rating + safety_index): {r2:.3f}")
    print(f"[INFO] Coefficients: tourist_rating={model.coef_[0]:.3f}, safety_index={model.coef_[1]:.3f}")
    print(f"[INFO] Intercept: {model.intercept_:.3f}")


# -----------------------------
# 7. Main
# -----------------------------

def main():
    csv_path = "cities.csv"
    out_dir = "figs"

    print(f"[INFO] Loading data from {csv_path} ...")
    df = load_data(csv_path)

    print("[INFO] Preprocessing & scaling ...")
    df_scaled = preprocess_data(df)

    print("[INFO] Computing THI ...")
    df_thi = compute_thi(df_scaled)

    print("[INFO] Correlation analysis ...")
    show_correlation(df_thi, out_dir)

    print("[INFO] Plotting THI ranking ...")
    plot_thi_ranking(df_thi, out_dir)

    print("[INFO] Running simple regression ...")
    simple_regression(df_thi)

    # Save processed data for report
    processed_path = "cities_processed_with_thi.csv"
    df_thi.to_csv(processed_path, index=False)
    print(f"[INFO] Processed data saved to {processed_path}")


if __name__ == "__main__":
    main()