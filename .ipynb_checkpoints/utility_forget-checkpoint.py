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
        requires_grad = (idx == i)  # solo la capa i queda activa
        for param in layer.parameters():
            param.requires_grad = requires_grad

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


def generar_espiral(N=1200, lamda=1.8, a=0, b=2 * pi, test_size=0.2, seed=42, plot=True):
    np.random.seed(seed)

    # ---------- 1. Generar espirales ----------
    theta = np.sqrt(np.random.rand(N)) * 5 * pi

    r_a = lamda * theta
    x_a = np.array([np.cos(theta) * r_a, np.sin(theta) * r_a]).T + np.random.randn(N, 2)

    r_b = -lamda * theta
    x_b = np.array([np.cos(theta) * r_b, np.sin(theta) * r_b]).T + np.random.randn(N, 2)

    # ---------- 2. Normalización ----------
    all_points = np.vstack((x_a, x_b))
    min_vals = all_points.min(axis=0)
    max_vals = all_points.max(axis=0)
    scaled = 2 * (all_points - min_vals) / (max_vals - min_vals) - 1

    x_a_scaled = scaled[:N]
    x_b_scaled = scaled[N:]

    # ---------- 3. DataFrame completo ----------
    res_a = np.append(x_a_scaled, np.zeros((N, 1)), axis=1)
    res_b = np.append(x_b_scaled, np.ones((N, 1)), axis=1)
    res = np.append(res_a, res_b, axis=0)
    df = pd.DataFrame(res, columns=["x", "y", "label"])

    # ---------- 4. ForgetSet (clase 0, theta entre a y b) ----------
    forget_indices = np.where((theta > a) & (theta < b))[0]
    forget_points = x_a_scaled[forget_indices]
    forget_labels = np.zeros((forget_points.shape[0], 1))
    forget_data = np.hstack((forget_points, forget_labels))
    forget_df = pd.DataFrame(forget_data, columns=["x", "y", "label"])

    # ---------- 5. RetainSet ----------
    x_a_retain = np.delete(x_a_scaled, forget_indices, axis=0)
    y_a_retain = np.zeros((x_a_retain.shape[0], 1))
    x_b_retain = x_b_scaled
    y_b_retain = np.ones((x_b_retain.shape[0], 1))

    retain_data = np.vstack((np.hstack((x_a_retain, y_a_retain)), np.hstack((x_b_retain, y_b_retain))))
    retain_df = pd.DataFrame(retain_data, columns=["x", "y", "label"])

    # ---------- 6. Split train/test ----------
    X = df[["x", "y"]].values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)

    train_df = pd.DataFrame(X_train, columns=["x", "y"])
    train_df["label"] = y_train
    test_df = pd.DataFrame(X_test, columns=["x", "y"])
    test_df["label"] = y_test

    # ---------- 7. Guardar CSVs ----------
    df.to_csv("result.csv", index=False)
    forget_df.to_csv("forget_set.csv", index=False)
    retain_df.to_csv("retain_set.csv", index=False)
    train_df.to_csv("train_set.csv", index=False)
    test_df.to_csv("test_set.csv", index=False)

    # ---------- 8. Visualización ----------
    if plot:
        plt.scatter(x_a_scaled[:, 0], x_a_scaled[:, 1], label="Clase 0", alpha=0.8)
        plt.scatter(x_b_scaled[:, 0], x_b_scaled[:, 1], label="Clase 1", alpha=0.8)
        plt.scatter(forget_df["x"], forget_df["y"], c="black", label="ForgetSet", s=30)
        plt.grid(True)
        plt.axis("equal")
        plt.legend()
        plt.show()


def entrenar_modelo_base(model_class = FourLayerClassifier, 
                         train_path="train_set.csv", 
                         test_path="test_set.csv", 
                         lr=0.01, 
                         batch_size=32, 
                         epochs=400, 
                         summary_flag=False,
                         save_path="modelo_base.pth",
                         early_stop=True,
                         patience=50,
                         tolerancia=1e-10):
    # ---------- 1. Cargar datos ----------
    train_df = pd.read_csv(train_path)
    X_train = torch.tensor(train_df[["x", "y"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["label"].values, dtype=torch.long)

    test_df = pd.read_csv(test_path)
    X_test = torch.tensor(test_df[["x", "y"]].values, dtype=torch.float32)
    y_test = torch.tensor(test_df["label"].values, dtype=torch.long)

    # ---------- 2. Datasets y Dataloaders ----------
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size)

    # ---------- 3. Instanciar modelo ----------
    model = model_class()

    # ---------- 4. Summary opcional ----------
    if summary_flag:
        summary(model, input_size=(batch_size, 2))

    # ---------- 5. Pérdida y optimizador ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ---------- Early stopping ----------
    best_loss = float('inf')
    epochs_no_improve = 0

    # ---------- 6. Entrenamiento ----------
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    # ---------- Early Stopping ----------
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = criterion(val_outputs, y_test).item()
    
        if val_loss < best_loss - tolerancia:  # mejora mínima
            best_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
    
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
    
        if early_stop and epochs_no_improve >= patience:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
            print(f"Early stopping en epoch {epoch+1}. No mejora en {patience} épocas consecutivas.")
            break

    # ---------- 8. Restaurar mejor modelo ----------
    if early_stop:
        model.load_state_dict(best_model_state)
        
    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
        print(f"\nAccuracy en test: {acc:.4f}")

    # ---------- 8. Guardado ----------
    torch.save(model, save_path)

    return model

def entrenar_modelo_base_line(model_class = FourLayerClassifier, 
                              train_path="retain_set.csv", 
                              test_path="test_set.csv", 
                              lr=0.01, 
                              batch_size=32, 
                              epochs=400, 
                              summary_flag=False,
                              save_path="modelo_base_line.pth",
                              early_stop=True,
                              patience=20,
                              tolerancia=1e-8):
    # ---------- 1. Cargar datos ----------
    train_df = pd.read_csv(train_path)
    X_train = torch.tensor(train_df[["x", "y"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["label"].values, dtype=torch.long)

    test_df = pd.read_csv(test_path)
    X_test = torch.tensor(test_df[["x", "y"]].values, dtype=torch.float32)
    y_test = torch.tensor(test_df["label"].values, dtype=torch.long)

    # ---------- 2. Datasets y Dataloaders ----------
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size)

    # ---------- 3. Instanciar modelo ----------
    model = model_class()

    # ---------- 4. Summary opcional ----------
    if summary_flag:
        summary(model, input_size=(batch_size, 2))

    # ---------- 5. Pérdida y optimizador ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # ---------- Early stopping ----------
    best_loss = float('inf')
    epochs_no_improve = 0

    # ---------- 6. Entrenamiento ----------
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
    # ---------- Early Stopping ----------
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = criterion(val_outputs, y_test).item()
    
        if val_loss < best_loss - tolerancia:  # mejora mínima
            best_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
    
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
    
        if early_stop and epochs_no_improve >= patience:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
            print(f"Early stopping en epoch {epoch+1}. No mejora en {patience} épocas consecutivas.")
            break
            
    # ---------- 7. Restaurar mejor modelo ----------
    if early_stop:
        model.load_state_dict(best_model_state)
        
    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
        print(f"\nAccuracy en test: {acc:.4f}")

    # ----------Guardado ----------
    torch.save(model, save_path)
    
    return model


def entrenar_modelo_forget(model_path="modelo_base.pth",
                           retain_path="retain_set.csv",
                           test_path="test_set.csv",
                           forget_path="forget_set.csv",
                           layer_i=1,
                           c=1.0,
                           v_gamma = 1,
                           epochs=100,
                           batch_size=32,
                           lr=0.005,
                           save_path="modelo_forget.pth",
                           summary_flag=False):
    # ---------- 1. Cargar datos ----------
    train_df = pd.read_csv(retain_path)
    X_train = torch.tensor(train_df[["x", "y"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["label"].values, dtype=torch.long)

    test_df = pd.read_csv(test_path)
    X_test = torch.tensor(test_df[["x", "y"]].values, dtype=torch.float32)
    y_test = torch.tensor(test_df["label"].values, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_dataset = TensorDataset(X_test, y_test)

    forget_df = pd.read_csv(forget_path)
    X_forget = torch.tensor(forget_df[["x", "y"]].values, dtype=torch.float32)
    y_forget = torch.tensor(forget_df["label"].values, dtype=torch.long)

    forget_loader = DataLoader(TensorDataset(X_forget, y_forget), batch_size=batch_size, shuffle=True)
    forget_dataset = TensorDataset(X_forget, y_forget)

    # ---------- 2. Cargar modelo entrenado ----------
    model = torch.load(model_path, weights_only=False)

    # ---------- 3. Congelar capas excepto layer_i ----------
    freeze_all_except_layer_i(model, layer_i)

    # ---------- 4. Definir pérdida personalizada y optimizador ----------
    criterion = CustomLoss(model, layer_index=layer_i, c=c, gamma=v_gamma, beta=1e-3)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # ---------- 5. Entrenamiento ----------
    metrics = []  # Para ce_loss y penalty
    forget_metrics = []  # Para forget rate y utilidad
    fBL = "modelo_base_line.pth"
    fMB = "modelo_base.pth"
    fMF = save_path
    df_retain = pd.read_csv("retain_set.csv")
    X_retain = df_retain[["x", "y"]].values
    y_retain = df_retain["label"].astype(int).values
    ce_loss = 0
    penalty = 0
    diff = 0
    
    torch.save(model, save_path)
    titulo = "img/epoch_0"
    img_path = "modelo_forget_0"
    plot_decision_boundary(save_path, X_retain, y_retain, titulo, screen = False)
    metrics.append([criterion.get_ce_loss(), criterion.get_penalty()])
    fr = float(forget_rate(fMF, fBL, forget_dataset))
    ut = utility_forget_model(fMF, fBL, test_dataset)
    forget_metrics.append([fr, ut])
    for epoch in range(epochs):
        model.train()
        for i, (batch_X, batch_y) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = model(batch_X)

            # Pérdida y regularización
            loss_total = criterion(outputs, batch_y, model)
            
            # Backward
            loss_total.backward()
            optimizer.step()
            #print(f"Epoch {epoch}/{epochs} - CE Loss: {criterion.get_ce_loss():.4f} | Custom Loss: {criterion.get_penalty():.4f}")
        # Guardar métricas
        metrics.append([criterion.get_ce_loss(), criterion.get_penalty()])

        torch.save(model, save_path)
        titulo = "img/epoch_"+str(epoch+1)
        img_path = "modelo_forget_"+str(epoch)
        plot_decision_boundary(save_path, X_retain, y_retain, titulo, screen = False)
        
        fr = float(forget_rate(fMF, fBL, forget_dataset))
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch}/{epochs} - CE Loss: {criterion.get_ce_loss():.4f} | Custom Loss: {criterion.get_penalty():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")
        
    # ---------- 6. Guardar modelo final ----------
    torch.save(model, save_path)
    
    print('OK')
    
    return model, metrics, forget_metrics

def entrenar_modelo_finetune(model_path="modelo_base.pth",
                   retain_path="retain_set.csv",
                   test_path="test_set.csv",
                   forget_path="forget_set.csv",
                   epochs=50,
                   batch_size=32,
                   lr=0.005,
                   save_path="modelo_finetune.pth"):
    
    # ---------- 1. Cargar datos ----------
    train_df = pd.read_csv(retain_path)
    X_train = torch.tensor(train_df[["x", "y"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["label"].values, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    
    test_df = pd.read_csv(test_path)
    X_test = torch.tensor(test_df[["x", "y"]].values, dtype=torch.float32)
    y_test = torch.tensor(test_df["label"].values, dtype=torch.long)
    test_dataset = TensorDataset(X_test, y_test)
    
    forget_df = pd.read_csv(forget_path)
    X_forget = torch.tensor(forget_df[["x", "y"]].values, dtype=torch.float32)
    y_forget = torch.tensor(forget_df["label"].values, dtype=torch.long)
    forget_dataset = TensorDataset(X_forget, y_forget)
    
    df_retain = pd.read_csv(retain_path)
    X_retain = df_retain[["x", "y"]].values
    y_retain = df_retain["label"].astype(int).values

    # ---------- 2. Cargar modelo ----------
    model = torch.load(model_path, weights_only=False)

    # ---------- 3. Definir pérdida y optimizador ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ---------- 4. Entrenamiento ----------
    metrics = []
    forget_metrics = []
    
    fBL = "modelo_base_line.pth"
    fMB = model_path
    fMF = save_path
    
    torch.save(model, save_path)
    
    fr = forget_rate(fMF, fBL, forget_dataset)
    ut = utility_forget_model(fMF, fBL, test_dataset)
    forget_metrics.append([fr, ut])
    print(f"Forget Rate: {fr:.4f} | Utility: {ut:.4f}")  
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
        metrics.append(loss.item())
        torch.save(model, save_path)

        fr = forget_rate(fMF, fBL, forget_dataset)
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")

    # ---------- 5. Guardar visualización ----------
    plot_decision_boundary(save_path, X_retain, y_retain, "img/finetunning", screen=False)
    torch.save(model, save_path)

    return model, metrics, forget_metrics

def entrenar_modelo_finetune_layer_i(model_path="modelo_base.pth",
                           retain_path="retain_set.csv",
                           test_path="test_set.csv",
                           forget_path="forget_set.csv",
                           layer_i=1,
                           epochs=50,
                           batch_size=32,
                           lr=0.005,
                           save_path="modelo_finetune.pth"):
    
    # ---------- 1. Cargar datos ----------
    train_df = pd.read_csv(retain_path)
    X_train = torch.tensor(train_df[["x", "y"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["label"].values, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    
    test_df = pd.read_csv(test_path)
    X_test = torch.tensor(test_df[["x", "y"]].values, dtype=torch.float32)
    y_test = torch.tensor(test_df["label"].values, dtype=torch.long)
    test_dataset = TensorDataset(X_test, y_test)
    
    forget_df = pd.read_csv(forget_path)
    X_forget = torch.tensor(forget_df[["x", "y"]].values, dtype=torch.float32)
    y_forget = torch.tensor(forget_df["label"].values, dtype=torch.long)
    forget_dataset = TensorDataset(X_forget, y_forget)
    
    df_retain = pd.read_csv(retain_path)
    X_retain = df_retain[["x", "y"]].values
    y_retain = df_retain["label"].astype(int).values

    # ---------- 2. Cargar modelo ----------
    model = torch.load(model_path, weights_only=False)

    # ---------- 3. Congelar capas excepto la layer_i ----------
    freeze_all_except_layer_i(model, layer_i)

    # ---------- 4. Definir pérdida y optimizador ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # ---------- 5. Entrenamiento ----------
    metrics = []
    forget_metrics = []
    
    fBL = "modelo_base_line.pth"
    fMB = model_path
    fMF = save_path

    torch.save(model, save_path)
    fr = forget_rate(fMF, fBL, forget_dataset)
    ut = utility_forget_model(fMF, fBL, test_dataset)
    forget_metrics.append([fr, ut])
    print(forget_metrics)
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
        metrics.append(loss.item())
        torch.save(model, save_path)

        fr = forget_rate(fMF, fBL, forget_dataset)
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")

    # ---------- 6. Guardar visualización ----------
    plot_decision_boundary(save_path, X_retain, y_retain, "img/finetunning", screen=False)
    torch.save(model, save_path)

    return model, metrics, forget_metrics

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
    
            