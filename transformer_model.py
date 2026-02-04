
import torch
import torch.nn as nn

class TransformerForecast(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4):
        super().__init__()

        self.embedding = nn.Linear(input_dim, d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                batch_first=True
            ),
            num_layers=2
        )

        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.embedding(x)
        attn_output = self.transformer(x)
        out = attn_output[:, -1, :]
        return self.fc(out)
