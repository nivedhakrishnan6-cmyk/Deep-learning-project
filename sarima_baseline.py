from data_generation import generate_data
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

df = generate_data()
series = df["target"]

train_size = int(len(series) * 0.8)
train, test = series[:train_size], series[train_size:]

model = SARIMAX(
    train,
    order=(1,1,1),
    seasonal_order=(1,1,1,24)
)

results = model.fit(disp=False)
forecast = results.forecast(steps=len(test))

mae = mean_absolute_error(test, forecast)
rmse = np.sqrt(mean_squared_error(test, forecast))
mape = np.mean(np.abs((test.values - forecast.values) / test.values)) * 100

print("SARIMA Baseline Evaluation")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.2f}%")
