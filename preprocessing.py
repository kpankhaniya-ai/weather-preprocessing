
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("weather.csv")

print("Missing Values:")
print(df.isnull().sum())

# Handle missing values
df = df.fillna(df.mean())

# Normalize temperature
scaler = MinMaxScaler()
df[["temperature"]] = scaler.fit_transform(
    df[["temperature"]]
)

print("\nProcessed Data:")
print(df)

df.to_csv("cleaned_weather.csv", index=False)

print("Preprocessing Completed")
