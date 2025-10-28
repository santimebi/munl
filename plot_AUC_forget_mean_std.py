import sys
import pandas as pd
import glob
import numpy as np
import re
import matplotlib.pyplot as plt



def plot_media_frate_forget(img_path=None):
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
        plot_histogram.append((AUC_4, f'\u03B3={g_value}, (4 epochs)'))
        plot_histogram.append((AUC_6, f'\u03B3={g_value}, (6 epochs)'))
        plot_histogram.append((AUC_8, f'\u03B3={g_value}, (8 epochs)'))
        plot_histogram.append((AUC_10, f'\u03B3={g_value}, (10 epochs)'))
        plot_histogram.append((AUC_50, f'\u03B3={g_value}, (50 epochs)'))
        plt.plot(range(len(mean_frate)), mean_frate, label=f'\u03B3={g_value}')

    plt.xlabel('epochs')
    plt.ylabel('Valor medio de FRate')
    plt.title('Media de FRate por epoch para cada gamma')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    # --- BLOQUE A: ordenar etiquetas g y crear posiciones X ---
    from collections import defaultdict

    # Normalizaciones (si no hay finetunning_layer_i, usa 1.0)
    norms = {
        4:  norm_4  if 'norm_4'  in locals() else 1.0,
        6:  norm_6  if 'norm_6'  in locals() else 1.0,
        8:  norm_8  if 'norm_8'  in locals() else 1.0,
        10: norm_10 if 'norm_10' in locals() else 1.0,
        50: norm_50 if 'norm_50' in locals() else 1.0,
    }

    # Acumular AUCs por g y por k (una lista por g)
    aucs = {4: defaultdict(list), 6: defaultdict(list), 8: defaultdict(list), 10: defaultdict(list), 50: defaultdict(list)}
    for g_value, files in results.items():
        g_label = f"\u03B3={g_value}"
        for file in files:
            fr = pd.read_csv(file)['FRate'].values
            for k in (4, 6, 8, 10, 50):
                v = fr[:k]
                if len(v) == 0: 
                    continue
                denom = norms[k] if norms[k] != 0 else 1.0
                auc_k = float(np.trapz(v, dx=1)) / denom
                aucs[k][g_label].append(auc_k)

    # Ordenar etiquetas g por su valor numérico
    unique_g = sorted({f"\u03B3={g}" for g in results.keys()}, key=lambda t: float(t.split('=')[1]))
    x = np.arange(len(unique_g))

    # Marcadores (conservando tu estilo)
    marker_map = {4: 's', 6: '^', 8: 'x', 10: '*', 50: 'o'}

    plt.figure(figsize=(12, 6))
    plt.axhline(y=1.0, linestyle='--', linewidth=2, label='Ref = 1')

    # Dibujar media ± std en la misma X para cada g (sin jitter)
    for k in (4, 6, 8, 10, 50):
        means = [np.mean(aucs[k][g]) if len(aucs[k][g]) else np.nan for g in unique_g]
        stds  = [np.std(aucs[k][g], ddof=1) if len(aucs[k][g]) > 1 else 0.0 for g in unique_g]
        plt.errorbar(
            x, means, yerr=stds,
            fmt=marker_map.get(k, 'o'),  # marcador por k
            ms=8, capsize=4, elinewidth=1.2, lw=0,
            label=f'{k} epochs'
        )

    plt.xticks(x, unique_g, rotation=45, ha='right')
    plt.xlabel('gamma'); plt.ylabel('AUC (media ± std)')
    plt.title('AUC normalizado por g con media ± std')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    if img_path != None:
        plt.savefig(f"{img_path}.png", dpi=300)



if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "None"
    plot_media_frate_forget(img_path=img_path)