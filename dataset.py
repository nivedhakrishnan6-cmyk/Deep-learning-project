
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_len=48):
        self.scaler = MinMaxScaler()
        scaled = self.scaler.fit_transform(data)

        self.X, self.y = [], []

        for i in range(len(scaled) - seq_len):
            self.X.append(scaled[i:i+seq_len])
            self.y.append(scaled[i+seq_len, 0])

        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
