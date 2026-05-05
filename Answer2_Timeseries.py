import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Create dataset
dates = pd.date_range(start="2021-01-01", end="2023-12-31", freq='D')
trend = np.linspace(120, 320, len(dates))
season = 40 * np.sin(2 * np.pi * dates.dayofyear / 365)
noise = np.random.normal(0, 8, len(dates))

sales = trend + season + noise
df = pd.DataFrame({"Date": dates, "Sales": sales})

# Preprocessing
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df['Sales'].fillna(method='ffill', inplace=True)

# Plot
plt.figure()
plt.plot(df['Sales'], color='blue')
plt.title("Sales Trend Over Time")
plt.show()

# Decomposition
decomp = seasonal_decompose(df['Sales'], model='additive', period=365)
decomp.plot()
plt.show()

# ADF Test
adf_result = adfuller(df['Sales'])
print("p-value:", adf_result[1])

# Differencing
df_diff = df['Sales'].diff().dropna()

# ARIMA Model
model = ARIMA(df['Sales'], order=(2,1,2))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=30)

plt.figure()
plt.plot(df['Sales'], label='Actual')
plt.plot(forecast, linestyle='dashed', label='Forecast')
plt.legend()
plt.show()

# Evaluation
train = df.iloc[:-30]
test = df.iloc[-30:]

model = ARIMA(train['Sales'], order=(2,1,2))
fit = model.fit()
pred = fit.forecast(30)

mae = mean_absolute_error(test['Sales'], pred)
rmse = np.sqrt(mean_squared_error(test['Sales'], pred))

print("MAE:", mae)
print("RMSE:", rmse)