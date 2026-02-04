import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from train import model, test_loader

def evaluate(model, loader):
    model.eval()
    preds, actuals = [], []

    with torch.no_grad():
        for X, y in loader:
            out = model(X).squeeze()
            preds.extend(out.numpy())
            actuals.extend(y.numpy())

    mae = mean_absolute_error(actuals, preds)
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    mape = np.mean(np.abs((np.array(actuals) - np.array(preds)) / np.array(actuals))) * 100

    return mae, rmse, mape

mae, rmse, mape = evaluate(model, test_loader)

print("Transformer Model Evaluation")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.2f}%")
