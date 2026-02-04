
import torch
from torch.utils.data import DataLoader
from transformer_model import TransformerForecast
from dataset import TimeSeriesDataset
from data_generation import generate_data

df = generate_data()
dataset = TimeSeriesDataset(df.values)

train_size = int(0.8 * len(dataset))
train_ds, test_ds = torch.utils.data.random_split(
    dataset, [train_size, len(dataset) - train_size]
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

model = TransformerForecast(input_dim=3)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

for epoch in range(10):
    model.train()
    total_loss = 0

    for X, y in train_loader:
        optimizer.zero_grad()
        preds = model(X).squeeze()
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
