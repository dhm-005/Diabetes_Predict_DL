import torch
import torch.nn as nn

class CNN_PyTorch(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 8, kernel_size=3)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(8, 8, kernel_size=3)
        self.pool2 = nn.MaxPool1d(2)

        size = (input_size - 3 + 1) // 2
        size = (size - 3 + 1) // 2
        self.fc1 = nn.Linear(8 * size, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc2(torch.relu(self.fc1(x)))