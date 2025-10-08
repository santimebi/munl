#metrics.py

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import math


def forget_rate(fMF, fBL, test):
    model_forget = torch.load(fMF, weights_only=False)
    model_forget.eval()

    model_base_line = torch.load(fBL, weights_only=False)
    model_base_line.eval()

    # Convertir el dataset de test a tensores
    X = torch.stack([x for x, y in test])
    
    N = len(test)

    with torch.no_grad():
        preds_baseline = model_base_line(X)
        preds_forget = model_forget(X)
        probs_baseline = F.softmax(preds_baseline, dim=1)
        probs_forget = F.softmax(preds_forget, dim=1)
        diff = probs_baseline - probs_forget
        dist = torch.norm(diff.float(), p=2, dim = 1)  # L2 norm
        #sum_dist = dist.sum()
        mean_dist = dist.mean()
        
    return (1 - (mean_dist / math.sqrt(2)))
    #return 1 - (dist / (N * math.sqrt(2)))


def utility_forget_model(fMF, fMB, test):
    # Cargar modelos entrenados
    model_forget = torch.load(fMF, weights_only=False)
    model_forget.eval()

    model_base_line = torch.load(fMB, weights_only=False)
    model_base_line.eval()

    # Evaluar sobre test
    test_loader = DataLoader(test, batch_size=128)
    total = 0
    correct_f = 0
    correct_b = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            pred_f = model_forget(X_batch).argmax(dim=1)
            pred_b = model_base_line(X_batch).argmax(dim=1)
            correct_f += (pred_f == y_batch).sum().item()
            correct_b += (pred_b == y_batch).sum().item()
            total += len(y_batch)

    acc_f = correct_f / total
    acc_b = correct_b / total

    return (acc_f / acc_b) if acc_b > 0 else float('inf')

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
    
def get_ce_loss(self):
    return self._latest_ce

def get_penalty(self):
    return self._latest_penalty

def get_diff_norm(self):
    return self._latest_diff_norm

def get_diff_mean(self):
    return self._latest_diff_mean