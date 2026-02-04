
import numpy as np
import pandas as pd

def generate_data(n_steps=3000):
    time = np.arange(n_steps)

    daily = np.sin(2 * np.pi * time / 24)
    weekly = np.sin(2 * np.pi * time / (24 * 7))
    trend = time * 0.0005
    noise = np.random.normal(0, 0.3, n_steps)

    target = 10 + daily + weekly + trend + noise

    feature_1 = daily + np.random.normal(0, 0.1, n_steps)
    feature_2 = weekly + np.random.normal(0, 0.1, n_steps)

    df = pd.DataFrame({
        "target": target,
        "daily": feature_1,
        "weekly": feature_2
    })

    return df
