#train.py
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F 
from viz import plot_decision_boundary
from losses import CustomLoss
from metrics import forget_rate, utility_forget_model
from models import FourLayerClassifier, freeze_all_except_layer_i
import numpy as np
import matplotlib.pyplot as plt
from utils import ensure_parent_dir


def entrenar_modelo_base(model_class = FourLayerClassifier, 
                         train_path="train_set.csv", 
                         test_path="test_set.csv", 
                         lr=0.01, 
                         batch_size=32, 
                         epochs=400, 
                         summary_flag=False,
                         save_path="modelo_base.pth",
                         early_stop=True,
                         best_model_state=True,
                         patience=50,
                         tolerancia=1e-10,
                         verbose=False):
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
    
        if (epoch + 1) % 20 == 0 and verbose:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")

        if early_stop and epochs_no_improve >= patience and verbose:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
            print(f"Early stopping en epoch {epoch+1}. No mejora en {patience} épocas consecutivas.")
            break

    # ---------- 8. Restaurar mejor modelo ----------
    if best_model_state:
        model.load_state_dict(best_model_state)
        
    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
        print(f"\nAccuracy en test: {acc:.4f}")

    # ---------- 8. Guardado ----------
    ensure_parent_dir(save_path)
    torch.save(model, save_path)

    return model, acc

def entrenar_modelo_base_line(model_class = FourLayerClassifier, 
                              train_path="retain_set.csv", 
                              test_path="test_set.csv", 
                              lr=0.01, 
                              batch_size=32, 
                              epochs=400, 
                              summary_flag=False,
                              save_path="modelo_baseline.pth",
                              early_stop=True,
                              best_model_state=True,
                              patience=20,
                              tolerancia=1e-8,
                              verbose=False):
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
    
        if (epoch + 1) % 20 == 0 and verbose:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
    
        if early_stop and epochs_no_improve >= patience and verbose:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")
            print(f"Early stopping en epoch {epoch+1}. No mejora en {patience} épocas consecutivas.")
            break
            
    # ---------- 7. Restaurar mejor modelo ----------
    if best_model_state:
        model.load_state_dict(best_model_state)
        
    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
        if verbose:
            print(f"\nAccuracy en test: {acc:.4f}")

    # ----------Guardado ----------
    ensure_parent_dir(save_path)
    torch.save(model, save_path)
    
    return model, acc


def entrenar_modelo_forget(model_path="modelo_base.pth",
                           retain_path="retain_set.csv",
                           test_path="test_set.csv",
                           forget_path="forget_set.csv",
                           layer_i=[1],
                           c=1.0,
                           v_gamma = 1,
                           epochs=100,
                           batch_size=32,
                           lr=0.005,
                           save_path="modelo_forget.pth",
                           epoch_save=False,
                           summary_flag=False,
                           verbose=False):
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
    fBL = "models/modelo_base_line.pth"
    fMB = "models/modelo_base.pth"
    fMF = save_path
    df_retain = pd.read_csv("DataSets/retain_set.csv")
    X_retain = df_retain[["x", "y"]].values
    y_retain = df_retain["label"].astype(int).values
    ce_loss = 0
    penalty = 0
    diff = 0
    p = ensure_parent_dir(save_path)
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

        p = ensure_parent_dir(save_path)
        torch.save(model, save_path)
        if epoch_save == True:
            save_subpath = save_path[:-4]
            save_subpath = save_subpath + f"/epoch{epoch+1}.pth"

            ensure_parent_dir(save_subpath)
            torch.save(model, save_subpath)

        #titulo = "img/epoch_"+str(epoch+1)
        #img_path = "modelo_forget_"+str(epoch)
        plot_decision_boundary(save_path, X_retain, y_retain, titulo, screen = False)
        
        fr = float(forget_rate(fMF, fBL, forget_dataset))
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])
        if (epoch % 10 == 0 or epoch == epochs - 1) and verbose:
            print(f"Epoch {epoch}/{epochs} - CE Loss: {criterion.get_ce_loss():.4f} | Custom Loss: {criterion.get_penalty():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")
        
    # ---------- 6. Guardar modelo final ----------
    torch.save(model, save_path)
    
    if verbose:
        print('OK')
    
    return model, metrics, forget_metrics

def entrenar_modelo_finetune(model_path="modelo_base.pth",
                   retain_path="retain_set.csv",
                   test_path="test_set.csv",
                   forget_path="forget_set.csv",
                   epochs=50,
                   batch_size=32,
                   lr=0.005,
                   save_path="modelo_finetune.pth",
                   epoch_save=False,
                   verbose=False):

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
    
    fBL = "models/modelo_base_line.pth"
    fMB = model_path
    fMF = save_path

    ensure_parent_dir(save_path)
    torch.save(model, save_path)
    
    fr = float(forget_rate(fMF, fBL, forget_dataset))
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

        p = ensure_parent_dir(save_path)
        torch.save(model, save_path)
        if epoch_save == True:
            save_subpath = save_path[:-4]
            save_subpath = save_subpath + f"/epoch{epoch+1}.pth"

            ensure_parent_dir(save_subpath)
            torch.save(model, save_subpath)

        fr = float(forget_rate(fMF, fBL, forget_dataset))
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])

        if (epoch % 10 == 0 or epoch == epochs - 1) and verbose:
            print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")

    # ---------- 5. Guardar visualización ----------
    plot_decision_boundary(save_path, X_retain, y_retain, "img/finetunning", screen=False)
    torch.save(model, save_path)

    return model, metrics, forget_metrics

def entrenar_modelo_finetune_layer_i(model_path="modelo_base.pth",
                           retain_path="retain_set.csv",
                           test_path="test_set.csv",
                           forget_path="forget_set.csv",
                           layer_i=[1],
                           epochs=50,
                           batch_size=32,
                           lr=0.005,
                           save_path="modelo_finetune.pth",
                           epoch_save=False,
                           verbose=False):
    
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
    
    fBL = "models/modelo_base_line.pth"
    fMB = model_path
    fMF = save_path

    torch.save(model, save_path)
    fr = float(forget_rate(fMF, fBL, forget_dataset))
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

        p = ensure_parent_dir(save_path)
        torch.save(model, save_path)
        if epoch_save == True:
            save_subpath = save_path[:-4]
            save_subpath = save_subpath + f"/epoch{epoch+1}.pth"

            ensure_parent_dir(save_subpath)
            torch.save(model, save_subpath)

        fr = float(forget_rate(fMF, fBL, forget_dataset))
        ut = utility_forget_model(fMF, fBL, test_dataset)
        forget_metrics.append([fr, ut])

        if (epoch % 10 == 0 or epoch == epochs - 1) and verbose:
            print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.4f} | Forget Rate: {fr:.4f} | Utility: {ut:.4f}")

    # ---------- 6. Guardar visualización ----------
    plot_decision_boundary(save_path, X_retain, y_retain, "img/finetunning", screen=False)
    torch.save(model, save_path)

    return model, metrics, forget_metrics
