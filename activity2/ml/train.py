import pandas as pd
import numpy as np
import joblib
import warnings
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Ignore warnings for cleaner terminal output
warnings.filterwarnings('ignore')

# 1. Load Dataset
print("Loading dataset...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "dataset", "carprice.csv")

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Could not find the dataset at: {dataset_path}")

df = pd.read_csv(dataset_path)

# 2. Data Cleaning
print("Cleaning data...")
df.replace('?', np.nan, inplace=True)
numeric_cols = ['normalized-losses', 'bore', 'stroke', 'horsepower', 'peak-rpm', 'price']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with missing target variable
df.dropna(subset=['price'], inplace=True)
df.drop_duplicates(inplace=True)

# Fill missing values (FIXED: using pd.api.types.is_numeric_dtype)
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col].fillna(df[col].median(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

# Outlier clipping
num_cols = df.select_dtypes(include=np.number).columns.drop('price')
for col in num_cols:
    lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
    df[col] = np.clip(df[col], lower, upper)

# 3. Feature Engineering
print("Engineering features...")
df['volume'] = df['length'] * df['width'] * df['height']
df['mpg_ratio'] = df['highway-mpg'] / df['city-mpg']
df_fe = df.drop(columns=['length', 'width', 'height', 'symboling'])

# Categorical Encoding
cat_cols = df_fe.select_dtypes(exclude=[np.number]).columns
df_encoded = pd.get_dummies(df_fe, columns=cat_cols, drop_first=True)

# 4. Create Initial X & Y
X_full = df_encoded.drop('price', axis=1)
y = df_encoded['price']

# 5. Transform Data (MinMax Scaling)
print("Scaling data and selecting Top 15 features...")
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_full), columns=X_full.columns)

# Select Top 15 Features (Based on correlation)
correlations = X_scaled.corrwith(y.reset_index(drop=True)).abs().sort_values(ascending=False)
top_15_features = correlations.head(15).index.tolist()

# Final X Dataset using only the top 15 features
X = X_scaled[top_15_features]

# 6. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 7. Create the model
print("Training model...")
model = GradientBoostingRegressor(n_estimators=100, random_state=42)

# 8. Train the Model
model.fit(X_train, y_train)

# 9. Test the Model
predictions = model.predict(X_test)

# 10. Evaluate Accuracy
accuracy = r2_score(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"Model Accuracy (R-Squared): {accuracy:.4f} ({(accuracy*100):.2f}%)")
print(f"Model Error (RMSE): ${rmse:.2f}")

# 11. Save the Model, Scaler, and Feature List inside the 'ml' folder
joblib.dump(model, os.path.join(BASE_DIR, "carprice_gb_model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "carprice_scaler.pkl"))
joblib.dump(top_15_features, os.path.join(BASE_DIR, "carprice_features.pkl"))

print("Deployment files (Model, Scaler, and Features) saved successfully!")