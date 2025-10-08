# viz.py

from matplotlib.colors import ListedColormap
import torch
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.image as mpimg



def plot_decision_boundary(path_model, X, y, title="Frontera de decisión", cmap=None, extra_points=None, screen = True, x_y_min_max=1.2):
    """
    Pinta la frontera de decisión del modelo sobre una malla.
    
    Parámetros:
    - model: modelo entrenado (PyTorch)
    - X: array de shape (n_samples, 2)
    - y: etiquetas (array de shape (n_samples,))
    - title: título del gráfico
    - cmap: colormap (opcional)
    - extra_points: dict con claves {'label': str, 'X': ndarray, 'color': str, 'size': int}
    """
    model = torch.load(path_model, weights_only=False)
    model.eval()

    # Crear malla
    h = 0.01
    x_min, x_max = -x_y_min_max, x_y_min_max
    y_min, y_max = -x_y_min_max, x_y_min_max
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.tensor(grid, dtype=torch.float32)

    # Evaluar
    with torch.no_grad():
        Z = model(grid_tensor).argmax(dim=1).numpy()
    Z = Z.reshape(xx.shape)

    # Colores
    if cmap is None:
        cmap = ListedColormap([plt.cm.tab10(0), plt.cm.tab10(1)])



    # Plot
    plt.figure(figsize=(8, 8))
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=cmap)

    # Datos reales
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolors='k', s=50, label="Datos")

    # Extra points (ej. ForgetSet)
    if extra_points is not None:
        for ep in extra_points:
            plt.scatter(ep["X"][:, 0], ep["X"][:, 1], c=ep["color"], s=ep["size"], label=ep["label"])
            

    plt.title(title, fontsize=24)
    plt.axis("equal")
    plt.grid(True)
    #plt.legend()
    plt.savefig(title)
    if screen:
        plt.show()
    else:
        plt.close()

def plot_summary(img_modelo_base, img_modelo_base_line, img_modelo_forget):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    # Cargar imágenes
    img1 = mpimg.imread(img_modelo_base)
    img2 = mpimg.imread(img_modelo_base_line)
    img3 = mpimg.imread(img_modelo_forget)
    
    # Mostrar en subplots
    axs[0].imshow(img1)
    axs[1].imshow(img2)
    axs[2].imshow(img3)
    
    for ax in axs:
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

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
    


