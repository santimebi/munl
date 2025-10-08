import numpy as np
from numpy import pi
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchsummary import summary
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import ListedColormap
import importlib





def get_layer_by_index(self, model, i):
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return linear_layers[i]




def vectors_mean(gamma, runs):
    df_vector = []
    for run in range(runs):
        df_vector.append(pd.read_csv(f"metrics/metrics_g{gamma}_r{run}.csv"))

    lenght = len(df_vector[run])
    vector_mean = []
    
    for run in range(runs):
        position_i = []
        for i in range(lenght):
            position_i.append(df_vector[run].iloc(i,0))
            
        vector_mean.append(np.mean(position_i))

    return vector_mean
    
            