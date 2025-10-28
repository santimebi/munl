#models.py
import torch.nn as nn
import torch
import torch.nn.functional as F


class SquareClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 64)
        self.fc5 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 2)

        # Declarar Dropouts
        self.dropout1 = nn.Dropout(p=0.2)  
        self.dropout2 = nn.Dropout(p=0.3)  
        self.dropout3 = nn.Dropout(p=0.4)  

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        x = self.dropout3(x)
        x = torch.relu(self.fc5(x))
        return self.out(x)  

class FourLayerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 16)
        self.out = nn.Linear(16, 2)

        # Declarar Dropouts
        self.dropout1 = nn.Dropout(p=0.3)  
        self.dropout2 = nn.Dropout(p=0.3)  

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        return self.out(x)  

def freeze_all_except_layer_i(model, i):
    # Identificar todas las capas lineales
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    
    for idx, layer in enumerate(linear_layers):
        requires_grad = (idx in i)  # solo las capas i quedan activas
        for param in layer.parameters():
            param.requires_grad = requires_grad

def get_layer_by_index(self, model, i):
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return linear_layers[i]
