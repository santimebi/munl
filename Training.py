import numpy as np
import pandas as pd
from numpy import pi
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchsummary import summary
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import ListedColormap
import importlib
from dataset import YinYangDataset
import dataset_generator
importlib.reload(dataset_generator)
from dataset_generator import yin_yang
from sklearn.neighbors import KNeighborsClassifier
import utility_forget
importlib.reload(utility_forget)
from utility_forget import SquareClassifier
from utility_forget import FourLayerClassifier
from utility_forget import generar_espiral
from utility_forget import entrenar_modelo_base
from utility_forget import entrenar_modelo_base_line
from utility_forget import entrenar_modelo_forget
from utility_forget import entrenar_modelo_finetune
from utility_forget import entrenar_modelo_finetune_layer_i
from utility_forget import plot_decision_boundary
from utility_forget import CustomLoss
from utility_forget import forget_rate
from utility_forget import utility_forget_model
from utility_forget import plot_summary
from utility_forget import freeze_all_except_layer_i
from utility_forget import relevancia
from utility_forget import plot_mapa_relevancia


entrenar_modelo_base_line(model_class = FourLayerClassifier, 
                              train_path="retain_set.csv", 
                              test_path="test_set.csv", 
                              lr=0.005, 
                              batch_size=32, 
                              epochs=400, 
                              summary_flag=False,
                              save_path="modelo_base_line.pth",
                              early_stop=True,
                              patience=20,
                              tolerancia=1e-8)

metrics=[]
# gamma = [0.001, 0.005, 0.05, 0.1, 0.3, 0.5, 0.8, 1, 1.5, 1.9, 2, 2.1, 3, 5]
# gamma = [0.001, 0.05, 0.3, 0.5, 1, 1.5, 1.9, 2, 2.1, 5]
gamma = [0.001, 0.5, 1, 2, 5]
for g in gamma:
    print(f"gamma = {g}")
    forget_return = entrenar_modelo_forget(model_path="modelo_base.pth",
                                           retain_path="retain_set.csv",
                                           test_path="test_set.csv",
                                           forget_path="forget_set.csv",
                                           layer_i=1,
                                           c=5.0,
                                           v_gamma = g,
                                           epochs=200,
                                           batch_size=32,
                                           lr=0.005,
                                           save_path="modelo_forget.pth",
                                           summary_flag=False)
    metrics.append(forget_return[2])

finetune_return = entrenar_modelo_finetune(model_path="modelo_base.pth",
                   retain_path="retain_set.csv",
                   test_path="test_set.csv",
                   forget_path="forget_set.csv",
                   epochs=200,
                   batch_size=32,
                   lr=0.005,
                   save_path="modelo_finetune.pth")

finetune_i_return = entrenar_modelo_finetune_layer_i(model_path="modelo_base.pth",
                           retain_path="retain_set.csv",
                           test_path="test_set.csv",
                           forget_path="forget_set.csv",
                           layer_i=1,
                           epochs=200,
                           batch_size=32,
                           lr=0.005,
                           save_path="modelo_finetune_i.pth")

f_finetune = []
for metric in finetune_return[2]:
    f_finetune.append(float(metric[0]))

u_finetune = []
for metric in finetune_return[2]:
    u_finetune.append(metric[1])



f_finetune_i = []
for metric in finetune_i_return[2]:
    f_finetune_i.append(float(metric[0]))

u_finetune_i = []
for metric in finetune_i_return[2]:
    u_finetune_i.append(metric[1])

# Crear DataFrame con las métricas de forget
df_metrics = pd.DataFrame(metrics, columns=["forget_rate", "utility"])
df_metrics["gamma"] = gamma

# Guardar en CSV
df_metrics.to_csv("metrics_forget.csv", index=False)

# Guardar también los resultados de finetune
df_finetune = pd.DataFrame({
    "forget_rate": f_finetune,
    "utility": u_finetune,
})

df_finetune.to_csv("metrics_finetune.csv", index=False)

# Y los de finetune con capa i
df_finetune_i = pd.DataFrame({
    "forget_rate": f_finetune_i,
    "utility": u_finetune_i,
})

df_finetune_i.to_csv("metrics_finetune_i.csv", index=False)