# losses.py
import torch
import torch.nn as nn

class CustomLoss(nn.Module):
    def __init__(self, model, layer_index, c=1, gamma=1, beta=1e-3):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss()
        self.layer_index = layer_index
        self.c = c
        self.gamma = gamma
        self.beta = beta

        # Guardar los pesos iniciales de la capa i
        layer = self.get_layer_by_index(model, layer_index)
        self.w = layer.weight.detach().clone()

        # Variables para guardar métricas
        self._latest_ce = 0.0
        self._latest_penalty = 0.0
        self._latest_diff_norm = 0.0
        self._latest_diff_mean = 0.0

    def forward(self, outputs, targets, model):
        loss_ce = self.cross_entropy(outputs, targets)
        current_layer = self.get_layer_by_index(model, self.layer_index)
        current_weights = current_layer.weight
        diff = abs(current_weights - self.w)
        norm = torch.norm(diff, p=2)
        penalty = self.c * torch.exp(-(norm + self.beta) ** self.gamma)

        # Guardar métricas
        self._latest_ce = loss_ce.item()
        self._latest_penalty = penalty.item()
        self._latest_diff_norm = norm.item()
        self._latest_diff_mean = diff.mean().item()

        return loss_ce + penalty
