import pandas as pd
import glob
import numpy as np
import re
import matplotlib.pyplot as plt

def plot_media_frate_forget():
    plot_histogram = []
    # Buscar todos los archivos CSV en la carpeta metrics/forget
    csv_files = glob.glob('metrics/forget/*.csv')
    # Buscar archivos finetunning en la carpeta forget/finetunning
    finetunning_files = glob.glob('metrics/forget/finetunning/*.csv')

    # Agrupar archivos por tipo de finetunning
    finetunning_layer_files = [f for f in finetunning_files if 'finetunning_layer_i' in f]
    finetunning_other_files = [f for f in finetunning_files if 'finetunning_layer_i' not in f and 'finetunning_' in f]
    plot_histogram = []
    # Procesar y añadir al plot los archivos finetunning_layer_i
    plt.figure(figsize=(10,6))

    if finetunning_layer_files:
        data = []
        for file in finetunning_layer_files:
            df = pd.read_csv(file)
            data.append(df['FRate'].values)
        arr = np.array(data)
        mean_frate = np.mean(arr, axis=0)
        std_frate = np.std(arr, axis=0)
        mean_frate_4 = mean_frate[:4]
        std_frate_4 = std_frate[:4]
        mean_frate_6 = mean_frate[:6]
        std_frate_6 = std_frate[:6]
        mean_frate_8 = mean_frate[:8]
        std_frate_8 = std_frate[:8]
        mean_frate_10 = mean_frate[:10]
        std_frate_10 = std_frate[:10]
        mean_frate_50 = mean_frate[:50]
        std_frate_50 = std_frate[:50]
        norm_4 = np.trapz(mean_frate_4)
        norm_6 = np.trapz(mean_frate_6)
        norm_8 = np.trapz(mean_frate_8)
        norm_10 = np.trapz(mean_frate_10)
        norm_50 = np.trapz(mean_frate_50)
        plt.plot(range(len(mean_frate)), mean_frate, label='finetunning_layer_i (media)')
    # Agrupar archivos por valor de g extraído del nombre
    results = {}
    for file in csv_files:
        match = re.search(r'g([\d\.]+)_', file)
        if match:
            g_value = match.group(1)
            results.setdefault(g_value, []).append(file)

    
    for g_value, files in results.items():
        data = []
        for file in files:
            df = pd.read_csv(file)
            data.append(df['FRate'].values)
        arr = np.array(data)
        mean_frate = np.mean(arr, axis=0)
        std_frate = np.std(arr, axis=0)
        mean_frate_4 = mean_frate[:4]
        mean_frate_6 = mean_frate[:6]
        mean_frate_8 = mean_frate[:8]
        mean_frate_10 = mean_frate[:10]
        mean_frate_50 = mean_frate[:50]
        std_frate_4 = std_frate[:4]
        std_frate_6 = std_frate[:6]
        std_frate_8 = std_frate[:8]
        std_frate_10 = std_frate[:10]
        std_frate_50 = std_frate[:50]
        AUC_4 = [np.trapz(x)/norm_4 for x in [mean_frate_4]]
        AUC_4 = float(AUC_4[0])
        AUC_6 = [np.trapz(x)/norm_6 for x in [mean_frate_6]]
        AUC_6 = float(AUC_6[0])
        AUC_8 = [np.trapz(x)/norm_8 for x in [mean_frate_8]]
        AUC_8 = float(AUC_8[0])
        AUC_10 = [np.trapz(x)/norm_10 for x in [mean_frate_10]]
        AUC_10 = float(AUC_10[0])
        AUC_50 = [np.trapz(x)/norm_50 for x in [mean_frate_50]]
        AUC_50 = float(AUC_50[0])
        plot_histogram.append((AUC_4, f'g={g_value}, (4 epochs)'))
        plot_histogram.append((AUC_6, f'g={g_value}, (6 epochs)'))
        plot_histogram.append((AUC_8, f'g={g_value}, (8 epochs)'))
        plot_histogram.append((AUC_10, f'g={g_value}, (10 epochs)'))
        plot_histogram.append((AUC_50, f'g={g_value}, (50 epochs)'))
        plt.plot(range(len(mean_frate)), mean_frate, label=f'g={g_value}')

    plt.xlabel('epochs')
    plt.ylabel('Valor medio de FRate')
    plt.title('Media de FRate por epoch para cada gamma')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    # --- BLOQUE A: ordenar etiquetas g y crear posiciones X ---
    labels_all = [lbl for (auc, lbl) in plot_histogram]        # 'g=..., (n epochs)'
    values_all = [float(auc) for (auc, lbl) in plot_histogram]

    # extraer g y k de cada punto
    g_list, k_list = [], []
    for s in labels_all:
        mg = re.match(r'(g=[^,]+)', s)               # "g=0.5"
        mk = re.search(r'\((\d+)\s*epochs\)', s)     # "4", "6", "8", "10"
        g_list.append(mg.group(1))
        k_list.append(int(mk.group(1)) if mk else None)

    # g únicos y ORDENADOS por su valor numérico
    unique_g = sorted(set(g_list), key=lambda t: float(t.split('=')[1]))
    xpos = {g: i for i, g in enumerate(unique_g)}    # mapa g -> índice X
    x = np.arange(len(unique_g))                     # ticks del eje X

    # --- BLOQUE B: construir grupos por k, ordenar por X y dibujar ---
    # groups: {k : lista de (x_idx, auc)}
    groups = {}
    for g, k, val in zip(g_list, k_list, values_all):
        groups.setdefault(k, []).append((xpos[g], val))

    # ordenar cada grupo por su X para alinear con unique_g
    for k in groups:
        groups[k].sort(key=lambda t: t[0])

    marker_map = {4: 's', 6: '^', 8: 'x', 10: '*', 50: "o"}
    default_marker = 'o'

    plt.figure(figsize=(12, 6))
    plt.axhline(y=1.0, linestyle='--', linewidth=2)  # referencia si AUC está normalizado

    for k, pts in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0])):
        xs = [p[0] for p in pts]    # posiciones X ya ordenadas
        ys = [p[1] for p in pts]
        plt.scatter(xs, ys, marker=marker_map.get(k, default_marker), s=90,
                    label=f'{k} epochs' if k else 'sin etiqueta')

    plt.xticks(x, unique_g, rotation=45, ha='right')
    plt.xlabel('g'); plt.ylabel('AUC')
    plt.title('Scatter de AUC por g y (n epochs)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()



if __name__ == "__main__":
    plot_media_frate_forget()