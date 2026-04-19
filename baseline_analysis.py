import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("--- Loading Real Data ---")
# Using the path from your terminal output
file_path = "Data Sources/spotify_tracks.csv"

try:
    df = pd.read_csv(file_path, low_memory=False)
    print(f"Original dataset shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: Could not find the file at {file_path}. Please check the path.")
    exit()

# 1. Drop rows with missing lyrics or target variable
df_cleaned = df.dropna(subset=["lyrics", "popularity"]).copy()

print("\n--- Applying Dual-Criteria Filter ---")
# 2. Calculate Word Count efficiently using pandas vectorized string operations
df_cleaned["lyric_word_count"] = df_cleaned["lyrics"].astype(str).str.split().str.len()

# 3. Identify and drop audiobooks (speechiness >= 0.66 AND word count > 800)
condition_audiobook = (df_cleaned["speechiness"] >= 0.66) & (
    df_cleaned["lyric_word_count"] > 800
)
audiobooks_found = condition_audiobook.sum()
df_cleaned = df_cleaned[~condition_audiobook]

print(f"Dropped {audiobooks_found} extreme outliers (audiobooks/spoken word).")
print(f"Cleaned dataset shape: {df_cleaned.shape}")

print("\n--- Step 3: Descriptive Statistics (Cleaned Data) ---")
# 4. Generate statistics for the relevant columns
features_of_interest = [
    "popularity",
    "valence",
    "danceability",
    "acousticness",
    "speechiness",
    "lyric_word_count",
]
desc_stats = df_cleaned[features_of_interest].describe()
print(desc_stats.round(2))

print("\n--- Step 4: Naive Baseline Performance ---")
# 5. Baseline Calculation
y_true = df_cleaned["popularity"].values

# The Naive Assumption: Predict the exact mean of the dataset for every single track
baseline_prediction = np.mean(y_true)
y_pred_naive = np.full_like(y_true, fill_value=baseline_prediction)

# Calculate MAE and RMSE
mae = mean_absolute_error(y_true, y_pred_naive)
rmse = np.sqrt(mean_squared_error(y_true, y_pred_naive))

print(f"Target Mean (Baseline Prediction): {baseline_prediction:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
