#data.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import os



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


def moons( n_samples: int = 1000,
    test_size: float = 0.2,
    random_state: int = 42,
    noise: float = 0.05,
    class_forget: int = 1,          # clase de la que tomaremos el bloque forget (0 ó 1)
    feature: str = "x",            # "x" o "y"
    bounds: tuple | None = None,    # (low, high) para fijar manualmente el intervalo
    target_frac: float = 0.30,      # fracción aproximada de ESA clase en TRAIN
    outdir: str = "data",
    prefix: str = "moons_dataset",
    plot: bool = False,
    dpi: int = 140
):
    # 1) Generar datos y DataFrame
    X, y = datasets.make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    df = pd.DataFrame(X, columns=["x", "y"])
    df["label"] = y

    # 2) Split clásico TRAIN / TEST (estratificado)
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=random_state
    )

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train_df[["x", "y"]])          # aprende min/max SOLO de train
    train_df[["x", "y"]] = scaler.transform(train_df[["x", "y"]])
    test_df[["x", "y"]]  = scaler.transform(test_df[["x", "y"]])

    result_df = df.copy()
    result_df[["x", "y"]] = scaler.transform(result_df[["x", "y"]])  # misma escala

    # 3) Elegir vecindad contigua dentro de TRAIN para FORGET sobre una sola clase
    if feature not in ("x", "y"):
        raise ValueError("feature debe ser 'x' o 'y'.")

    train_class = train_df[train_df["label"] == class_forget].copy()
    n_class = len(train_class)
    if n_class == 0:
        raise ValueError(f"No hay ejemplos en TRAIN de la clase {class_forget}.")

    # Caso A: límites dados por el usuario
    if bounds is not None:
        low, high = bounds
        if low > high:
            low, high = high, low
    else:
        # Caso B: escoger automáticamente una ventana contigua ~ target_frac
        k = max(1, int(round(target_frac * n_class)))
        # Ordenamos por la feature y buscamos la ventana de tamaño k con menor ancho (más “compacta”)
        vals = train_class[feature].to_numpy()
        order = np.argsort(vals)
        vals_sorted = vals[order]

        # sliding window para minimizar el ancho del intervalo
        best_i, best_width = 0, np.inf
        if k >= len(vals_sorted):
            # si k >= n_class, toda la clase es el intervalo
            low, high = vals_sorted[0], vals_sorted[-1]
        else:
            for i in range(0, len(vals_sorted) - k + 1):
                width = vals_sorted[i + k - 1] - vals_sorted[i]
                if width < best_width:
                    best_width = width
                    best_i = i
            low, high = vals_sorted[best_i], vals_sorted[best_i + k - 1]

    # 4) Definir FORGET como los puntos de ESA clase con feature en [low, high]
    mask_forget = (train_df["label"] == class_forget) & (train_df[feature].between(low, high, inclusive="both"))
    forget_df = train_df[mask_forget].copy()
    retain_df = train_df[~mask_forget].copy()

    # Seguridad: si por límites estrictos no hay nada, relajamos mínimamente
    if len(forget_df) == 0:
        # expandimos un 1% del rango total de la feature en TRAIN y reintentamos
        f_vals = train_df[feature].to_numpy()
        eps = 0.01 * (np.max(f_vals) - np.min(f_vals))
        mask_forget = (train_df["label"] == class_forget) & (train_df[feature].between(low - eps, high + eps, inclusive="both"))
        forget_df = train_df[mask_forget].copy()
        retain_df = train_df[~mask_forget].copy()

    # 5) Guardar a disco
    os.makedirs(outdir, exist_ok=True)
    paths = {
        "result_df":  os.path.join(outdir, f"{prefix}_result.csv"),
        "train_df":  os.path.join(outdir, f"{prefix}_train.csv"),
        "test_df":   os.path.join(outdir, f"{prefix}_test.csv"),
        "forget_df": os.path.join(outdir, f"{prefix}_forget.csv"),
        "retain_df": os.path.join(outdir, f"{prefix}_retain.csv"),
        "meta":      os.path.join(outdir, f"{prefix}_meta.txt"),
    }
    
    result_df.to_csv(paths["result_df"], index=False)
    train_df.to_csv(paths["train_df"], index=False)
    test_df.to_csv(paths["test_df"], index=False)
    forget_df.to_csv(paths["forget_df"], index=False)
    retain_df.to_csv(paths["retain_df"], index=False)

     # 5) Plots opcionales
    plot_paths = {}
    if plot:
        # Scatter TRAIN con forget resaltado
        fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
        # retain
        ax.scatter(retain_df["x"], retain_df["y"],
                   s=16, alpha=0.7, label="retain (train)", marker="o")
        # forget
        ax.scatter(forget_df["x"], forget_df["y"],
                   s=30, alpha=0.95, label="forget (train)", marker="o", edgecolors="k")
        # banda de intervalo
        if feature == "x":
            ax.axvspan(low, high, alpha=0.12, label=f"{feature}∈[{low:.2f},{high:.2f}]")
        else:  # y
            ax.axhspan(low, high, alpha=0.12, label=f"{feature}∈[{low:.2f},{high:.2f}]")
        ax.set_title(f"Train split — clase {class_forget} (forget) • vecindad en {feature}")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="best")
        plot_paths["train_scatter"] = os.path.join(outdir, f"{prefix}_train_scatter.png")
        fig.tight_layout(); fig.savefig(plot_paths["train_scatter"]); plt.close(fig)

        # Scatter TEST para referencia
        fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
        for c in [0, 1]:
            sub = test_df[test_df["label"] == c]
            ax.scatter(sub["x"], sub["y"], s=16, alpha=0.7, label=f"test class {c}")
        ax.set_title("Test split (referencia)")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="best")
        plot_paths["test_scatter"] = os.path.join(outdir, f"{prefix}_test_scatter.png")
        fig.tight_layout(); fig.savefig(plot_paths["test_scatter"]); plt.close(fig)


def yin_yang_disk(
    n_samples: int = 1000,
    test_size: float = 0.2,
    random_state: int = 42,
    # Split forget/retain
    class_forget: int = 1,          # 0 ó 1
    target_frac: float = 0.30,      # fracción aprox. de ESA clase en TRAIN dentro del disco
    # Opción para fijar el disco manualmente (si se pasa, se usa tal cual)
    disk_center: tuple | None = None,   # (cx, cy)
    disk_radius: float | None = None,   # r
    # Guardado
    outdir: str = "data",
    prefix: str = "yinyang_dataset",
    # Plot
    plot: bool = False,
    dpi: int = 140
):
    """
    Genera Yin-Yang, hace train/test y dentro de train crea forget/retain
    tomando un DISCO compacto 2D de una sola clase (aprox. target_frac).
    """
    # ---------- 1) Generar datos Yin-Yang ----------
    rng = np.random.default_rng(random_state)
    r_max = 1.0
    r = rng.uniform(low=0.0, high=r_max**2, size=n_samples)
    theta = rng.uniform(low=0.0, high=1.0, size=n_samples) * 2 * np.pi
    x = np.sqrt(r) * np.cos(theta)
    y = np.sqrt(r) * np.sin(theta)
    X = np.vstack([x, y]).T
    labels = np.empty((len(X),), dtype=int)

    center_x_u, center_y_u, radius_u = 0.0,  0.5, 0.5
    center_x_l, center_y_l, radius_l = 0.0, -0.5, 0.5

    for i, (xi, yi) in enumerate(X):
        if ((xi > 0) and ((xi - center_x_u)**2 + (yi - center_y_u)**2 >= radius_u**2)) or \
           ((xi < 0) and ((xi - center_x_l)**2 + (yi - center_y_l)**2 <  radius_l**2)):
            labels[i] = 1
        else:
            labels[i] = 0
        if (xi - 0.0)**2 + (yi - 0.5)**2 < 0.15**2:
            labels[i] = 1
        if (xi - 0.0)**2 + (yi + 0.5)**2 < 0.15**2:
            labels[i] = 0

    df = pd.DataFrame(X, columns=["x", "y"])
    df["label"] = labels

    # ---------- 2) Split train/test ----------
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=random_state
    )

    # ---------- 3) Disco forget dentro de TRAIN ----------
    cls_train = train_df[train_df["label"] == class_forget].copy()
    if len(cls_train) == 0:
        raise ValueError(f"No hay ejemplos en TRAIN de la clase {class_forget}.")

    # Si el usuario fija (centro, radio), lo usamos
    if (disk_center is not None) and (disk_radius is not None):
        cx, cy = map(float, disk_center)
        r = float(disk_radius)
    else:
        # Elegimos automáticamente el disco "más denso" que cubra k ≈ target_frac * n_clase
        k = max(1, int(round(target_frac * len(cls_train))))
        P = cls_train[["x", "y"]].to_numpy()

        # Para cada punto p_i, calculamos la distancia al k-ésimo vecino más cercano
        # (incluyéndose a sí mismo). Elegimos i con radio mínimo.
        # Complejidad O(n^2), suficiente para tamaños típicos de toy datasets.
        # Si necesitas acelerar, se puede usar BallTree/FAISS.
        dmin = np.inf
        best_i = 0
        for i in range(len(P)):
            dists = np.sqrt(np.sum((P - P[i])**2, axis=1))
            # ordenamos y cogemos la k-ésima distancia (0-index: k-1)
            dk = np.partition(dists, k-1)[k-1] if k-1 < len(dists) else dists.max()
            if dk < dmin:
                dmin = dk
                best_i = i
        cx, cy = P[best_i]
        r = float(dmin)

        # Nota: con este r, el disco contiene al menos k puntos de la clase.
        # Puede ser algo > target_frac si hay empates a la misma distancia.

    # Máscara del disco sobre TRAIN (solo clase_forget entra al forget)
    dx = train_df["x"].to_numpy() - cx
    dy = train_df["y"].to_numpy() - cy
    in_disk = (dx*dx + dy*dy) <= (r*r)
    mask_forget = (train_df["label"] == class_forget) & in_disk

    forget_df = train_df[mask_forget].copy()
    retain_df = train_df[~mask_forget].copy()

    # Seguridad: si por algún motivo no hay puntos, ampliamos r un 5%
    if len(forget_df) == 0:
        r *= 1.05
        in_disk = (dx*dx + dy*dy) <= (r*r)
        mask_forget = (train_df["label"] == class_forget) & in_disk
        forget_df = train_df[mask_forget].copy()
        retain_df = train_df[~mask_forget].copy()

    # ---------- 4) Guardar ----------
    os.makedirs(outdir, exist_ok=True)
    paths = {
        "result_df":  os.path.join(outdir, f"{prefix}_result.csv"),
        "train_df":  os.path.join(outdir, f"{prefix}_train.csv"),
        "test_df":   os.path.join(outdir, f"{prefix}_test.csv"),
        "forget_df": os.path.join(outdir, f"{prefix}_forget.csv"),
        "retain_df": os.path.join(outdir, f"{prefix}_retain.csv"),
        "meta":      os.path.join(outdir, f"{prefix}_meta.txt"),
    }
    df.to_csv(paths["result_df"], index=False)
    train_df.to_csv(paths["train_df"], index=False)
    test_df.to_csv(paths["test_df"], index=False)
    forget_df.to_csv(paths["forget_df"], index=False)
    retain_df.to_csv(paths["retain_df"], index=False)

    with open(paths["meta"], "w", encoding="utf-8") as fh:
        fh.write(
            f"dataset: yinyang\n"
            f"class_forget: {class_forget}\n"
            f"disk_center: ({cx:.6f}, {cy:.6f})\n"
            f"disk_radius: {r:.6f}\n"
            f"train_size: {len(train_df)} | test_size: {len(test_df)}\n"
            f"forget_size: {len(forget_df)} | retain_size: {len(retain_df)}\n"
            f"target_frac_clase({class_forget})≈{target_frac}\n"
        )

    # ---------- 5) Plot opcional ----------
    plot_paths = {}
    if plot:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        # Máscaras por clase en TRAIN
        train_c0 = (train_df["label"] == 0)
        train_c1 = (train_df["label"] == 1)

        # Disco (ya tienes cx, cy, r y mask_forget calculados)
        fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)

        # RETAIN por clase (sin los puntos en forget)
        ax.scatter(
            train_df.loc[train_c0 & ~mask_forget, "x"],
            train_df.loc[train_c0 & ~mask_forget, "y"],
            s=16, alpha=0.7, label="retain class 0", marker="o"
        )
        ax.scatter(
            train_df.loc[train_c1 & ~mask_forget, "x"],
            train_df.loc[train_c1 & ~mask_forget, "y"],
            s=16, alpha=0.7, label="retain class 1", marker="^"
        )

        # FORGET (subconjunto de una sola clase)
        ax.scatter(
            forget_df["x"], forget_df["y"],
            s=30, alpha=0.95, label=f"forget (class {class_forget})",
            marker="o", edgecolors="k"
        )

        # Circunferencia del disco
        circ = Circle((cx, cy), r, fill=False, linewidth=2, alpha=0.9)
        ax.add_patch(circ)

        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Yin-Yang — Train; disco clase {class_forget}")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="best")

        plot_paths["train_scatter"] = os.path.join(outdir, f"{prefix}_train_scatter.png")
        fig.tight_layout(); fig.savefig(plot_paths["train_scatter"]); plt.close(fig)

        # TEST (referencia)
        fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
        for c, mk, lab in [(0, "o", "test class 0"), (1, "^", "test class 1")]:
            sub = test_df[test_df["label"] == c]
            ax.scatter(sub["x"], sub["y"], s=16, alpha=0.7, label=lab, marker=mk)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Yin-Yang — Test (referencia)")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="best")
        plot_paths["test_scatter"] = os.path.join(outdir, f"{prefix}_test_scatter.png")
        fig.tight_layout(); fig.savefig(plot_paths["test_scatter"]); plt.close(fig)

    return {
        "train_df": train_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "forget_df": forget_df.reset_index(drop=True),
        "retain_df": retain_df.reset_index(drop=True),
        "disk_center": (float(cx), float(cy)),
        "disk_radius": float(r),
        "paths": paths,
        "plot_paths": plot_paths
    }