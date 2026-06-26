import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/weatherHistory.csv")

df = df[['Formatted Date', 'Temperature (C)']]
df.columns = ['Date', 'Temperature']

df['Date'] = pd.to_datetime(df['Date'], utc=True)
df.dropna(inplace=True)

# Convert dates into numbers
df['Day_Number'] = range(len(df))

# Features and target
X = df[['Day_Number']]
y = df['Temperature']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

pred = model.predict(X)

score = r2_score(y, pred)

print(f"Model Accuracy (R² Score): {score:.4f}")

future_days = pd.DataFrame({
    'Day_Number': range(len(df), len(df) + 30)
})

predictions = model.predict(future_days)

print("Next 30 Predicted Temperatures:")

for i, temp in enumerate(predictions, start=1):
    print(f"Day {i}: {temp:.2f} °C")

plt.figure(figsize=(12, 6))

# Plot only the last 500 historical data points
plt.plot(
    df['Day_Number'].tail(500),
    df['Temperature'].tail(500),
    label='Historical Temperature'
)

# Plot future predictions
plt.plot(
    range(len(df), len(df) + 30),
    predictions,
    color='red',
    linewidth=2,
    label='Predicted Temperature'
)

plt.title("Weather Temperature Prediction")
plt.xlabel("Day Number")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(True)

plt.savefig("images/temperature_prediction.png", dpi=300, bbox_inches="tight")

print("\nTemperature prediction graph saved in images folder.")