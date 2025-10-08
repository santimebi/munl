# viz.py

from matplotlib.colors import ListedColormap
import torch
import matplotlib as plt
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



    def get_sample(self, goal=None):
        # sample until goal is satisfied
        found_sample_yet = False
        while not found_sample_yet:
            # sample x,y coordinates
            x, y = self.rng.rand(2) * 2. * self.r_big
            # check if within yin-yang circle
            if np.sqrt((x - self.r_big)**2 + (y - self.r_big)**2) > self.r_big:
                continue
            # check if they have the same class as the goal for this sample
            c = self.which_class(x, y)
            if goal is None or c == goal:
                found_sample_yet = True
                break
        return x, y, c

    def which_class(self, x, y):
        # equations inspired by
        # https://link.springer.com/content/pdf/10.1007/11564126_19.pdf
        d_right = self.dist_to_right_dot(x, y)
        d_left = self.dist_to_left_dot(x, y)
        criterion1 = d_right <= self.r_small
        criterion2 = d_left > self.r_small and d_left <= 0.5 * self.r_big
        criterion3 = y > self.r_big and d_right > 0.5 * self.r_big
        is_yin = criterion1 or criterion2 or criterion3
        is_circles = d_right < self.r_small or d_left < self.r_small
        if is_circles:
            return 2
        return int(is_yin)

    def dist_to_right_dot(self, x, y):
        return np.sqrt((x - 1.5 * self.r_big)**2 + (y - self.r_big)**2)

    def dist_to_left_dot(self, x, y):
        return np.sqrt((x - 0.5 * self.r_big)**2 + (y - self.r_big)**2)

    def __getitem__(self, index):
        sample = (self.__vals[index].copy(), self.__cs[index])
        if self.transform:
            sample = self.transform(sample)
        return sample

    def __len__(self):
        return len(self.__cs)






def relevancia(puntos_path, modelo_path):
    """
    Calcula la relevancia de cada punto en función de las predicciones del modelo.

    Parámetros:
    - puntos: array-like de shape (n_samples, 2), coordenadas (x, y)
    - modelo_path: ruta al archivo del modelo entrenado (.pth)

    Retorna:
    - mapa_relevancia: lista de tuplas (punto, relevancia)
    """
    puntos = pd.read_csv(puntos_path)
    X = torch.tensor(puntos[["x", "y"]].values, dtype=torch.float32)

    # Cargar modelo
    modelo = torch.load(modelo_path, weights_only=False)
    modelo.eval()

    # Evaluar y aplicar softmax
    with torch.no_grad():
        logits = modelo(X)
        probs = F.softmax(logits, dim=1)

    # Calcular relevancia para cada punto
    mapa_relevancia = []
    for i in range(len(X)):
        p0 = probs[i, 0].item()
        p1 = probs[i, 1].item()
        if p0 > p1:
            h0=1
            h1=0
        else:
            h0=0
            h1=1
        relev = (1 - (p0**2 + p1**2)) / 0.5  # Normalizado en [0,1]
        #relev = math.sqrt((p0-h0)**2 + (p1-h1)**2)
        punto = puntos[["x", "y"]].iloc[i].values
        mapa_relevancia.append((punto, relev))

    return mapa_relevancia

def plot_mapa_relevancia(puntos_path, modelo_path, title="Mapa de Calor de Relevancia"):
    """
    Calcula y plotea un mapa de calor de relevancia para un conjunto de puntos.

    Parámetros:
    - puntos: array-like (n_samples, 2)
    - modelo_path: ruta al modelo entrenado (.pth)
    - title: título del gráfico
    """
    mapa = relevancia(puntos_path, modelo_path)

    # Separar coordenadas y relevancias
    xs = [p[0][0] for p in mapa]
    ys = [p[0][1] for p in mapa]
    rs = [p[1] for p in mapa]  # relevancia

    # Crear scatter plot codificado por color
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(xs, ys, c=rs, cmap="hot", s=50, edgecolors="k", alpha=0.8)
    plt.colorbar(sc, label="Relevancia")
    plt.title(title, fontsize=18)
    plt.grid(True)
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()
