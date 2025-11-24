import torch
import torch.nn as nn

class ReasonModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

def reason_score(text: str) -> float:
    model = ReasonModel()
    vector = torch.tensor([len(text) % 64] * 64).float() # toy reasoning
    score = model(vector)
    return float(score.detach().numpy())