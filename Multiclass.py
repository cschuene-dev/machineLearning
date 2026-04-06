# Model multiclass
import torch.nn as nn

class Multiclass(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.hidden1 = nn.Linear(input_dim, 128)
        self.act1 = nn.ReLU()
        self.hidden2 = nn.Linear(128, 64)
        self.act2 = nn.ReLU()
        self.output = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.act1(self.hidden1(x))
        x = self.act2(self.hidden2(x))
        x = self.output(x)
        return x