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

generar_espiral(N=1200, lamda=1.8, a=0, b=2 * pi, test_size=0.2, seed=41, plot=True)

entrenar_modelo_base(model_class = FourLayerClassifier, 
                         train_path="train_set.csv", 
                         test_path="test_set.csv", 
                         lr=0.005, 
                         batch_size=32, 
                         epochs=400, 
                         summary_flag=False,
                         save_path="modelo_base.pth",
                         early_stop=True,
                         patience=50,
                         tolerancia=1e-15)