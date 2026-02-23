
#1. Imports
import torch
import torch.nn as nn
import numpy as np


#2. Device Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#3. LSTM Basics
input_size = 9
hidden_size = 16
num_layers = 2

lstm = nn.LSTM(input_size, hidden_size, num_layers).to(device)


#4. Dummy Data + Forward Pass
seq_length = 5
batch_size = 2

X = torch.rand(seq_length, batch_size, input_size).to(device)

H = torch.zeros(num_layers, batch_size, hidden_size).to(device)
C = torch.zeros(num_layers, batch_size, hidden_size).to(device)

hidden = (H, C)

y, h = lstm(X, hidden)

print("LSTM Output shape:", y.shape)
print("Hidden shape:", h[0].shape)
print("Cell shape:", h[1].shape)


#5. LSTM Parameters
for name, param in lstm.named_parameters():
    if "weight" in name:
        print(name, list(param.shape))


#6. LSTM Model Class
class LSTMnet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        y, hidden = self.lstm(x)
        out = self.fc(y)
        return out, hidden


#7. Model Initialization
net = LSTMnet(input_size, hidden_size, num_layers).to(device)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)


#8. Training Loop
X = torch.rand(seq_length, batch_size, input_size).to(device)
y = torch.rand(seq_length, batch_size, 1).to(device)

epochs = 10

for epoch in range(epochs):
    optimizer.zero_grad()

    y_hat, _ = net(X)
    loss = loss_fn(y_hat, y)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")


#9. GRU Basics
gru = nn.GRU(input_size, hidden_size, num_layers).to(device)


#10. GRU Forward Pass
X = torch.rand(seq_length, batch_size, input_size).to(device)
H = torch.zeros(num_layers, batch_size, hidden_size).to(device)

y, h = gru(X, H)

print("GRU Output shape:", y.shape)
print("GRU Hidden shape:", h.shape)


#11. GRU Parameters
for name, param in gru.named_parameters():
    print(name, list(param.shape))
