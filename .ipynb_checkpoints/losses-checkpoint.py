# losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import freeze_all_except_layer_i
from models import get_layer_by_index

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

    def get_layer_by_index(self, model, i):
        linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        return linear_layers[i]

    def get_ce_loss(self):
        return self._latest_ce

    def get_penalty(self):
        return self._latest_penalty

    def get_diff_norm(self):
        return self._latest_diff_norm

    def get_diff_mean(self):
        return self._latest_diff_mean