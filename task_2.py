import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

# ==========================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# ==========================================

# Load dataset
df = pd.read_csv("D:/Retail_project/nvida_stock_prices.csv")

print("=" * 50)
print("PREDICTIVE MODELING USING ML")
print("=" * 50)

# ==========================================
# 1. DATA CLEANING
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove missing values
df = df.dropna()

# Remove duplicates
df = df.drop_duplicates()

print("\nDataset Shape After Cleaning:")
print(df.shape)

# ==========================================
# 2. FEATURE SELECTION
# ==========================================

# Input features
X = df[['Open', 'High', 'Low', 'Volume']]

# Target variable
y = df['Close']

print("\nSelected Features:")
print(X.head())

# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Size:", len(X_train))
print("Testing Size:", len(X_test))

# ==========================================
# 4. MODEL TRAINING
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel trained successfully!")

# ==========================================
# 5. PREDICTION
# ==========================================

predictions = model.predict(X_test)

print("\nSample Predictions:")
print(predictions[:5])

# ==========================================
# 6. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print("\nModel Performance:")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# ==========================================
# 7. VISUALIZATION
# ==========================================

plt.figure(figsize=(8,5))

plt.scatter(
    y_test,
    predictions
)

plt.xlabel("Actual Close Price")
plt.ylabel("Predicted Close Price")

plt.title(
    "Actual vs Predicted Stock Price"
)

plt.grid(True)

plt.show()

# ==========================================
# 8. CONCLUSION
# ==========================================

print("\nConclusion:")
print(
    "A Linear Regression model was built "
    "to predict NVIDIA stock closing prices "
    "using historical stock market data."
)