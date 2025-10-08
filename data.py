#data.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split



def generar_espiral(N=1200, lamda=1.8, a=0, b=2 * np.pi, test_size=0.2, seed=42, plot=True):
    np.random.seed(seed)

    # ---------- 1. Generar espirales ----------
    theta = np.sqrt(np.random.rand(N)) * 5 * np.pi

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
    df.to_csv("DataSets/result.csv", index=False)
    forget_df.to_csv("DataSets/forget_set.csv", index=False)
    retain_df.to_csv("DataSets/retain_set.csv", index=False)
    train_df.to_csv("DataSets/train_set.csv", index=False)
    test_df.to_csv("DataSets/test_set.csv", index=False)

    # ---------- 8. Visualización ----------
    if plot:
        plt.scatter(x_a_scaled[:, 0], x_a_scaled[:, 1], label="Clase 0", alpha=0.8)
        plt.scatter(x_b_scaled[:, 0], x_b_scaled[:, 1], label="Clase 1", alpha=0.8)
        plt.scatter(forget_df["x"], forget_df["y"], c="black", label="ForgetSet", s=30)
        plt.grid(True)
        plt.axis("equal")
        plt.legend()
        plt.show()
