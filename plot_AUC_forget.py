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
        mean_frate_4 = mean_frate[:4]
        mean_frate_6 = mean_frate[:6]
        mean_frate_8 = mean_frate[:8]
        mean_frate_10 = mean_frate[:10]
        norm_4 = np.trapz(mean_frate_4)
        norm_6 = np.trapz(mean_frate_6)
        norm_8 = np.trapz(mean_frate_8)
        norm_10 = np.trapz(mean_frate_10)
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
        mean_frate_4 = mean_frate[:4]
        mean_frate_6 = mean_frate[:6]
        mean_frate_8 = mean_frate[:8]
        mean_frate_10 = mean_frate[:10]
        AUC_4 = [np.trapz(x)/norm_4 for x in [mean_frate_4]]
        AUC_4 = float(AUC_4[0])
        AUC_6 = [np.trapz(x)/norm_6 for x in [mean_frate_6]]
        AUC_6 = float(AUC_6[0])
        AUC_8 = [np.trapz(x)/norm_8 for x in [mean_frate_8]]
        AUC_8 = float(AUC_8[0])
        AUC_10 = [np.trapz(x)/norm_10 for x in [mean_frate_10]]
        AUC_10 = float(AUC_10[0])
        plot_histogram.append((AUC_4, f'g={g_value}, (4 epochs)'))
        plot_histogram.append((AUC_6, f'g={g_value}, (6 epochs)'))
        plot_histogram.append((AUC_8, f'g={g_value}, (8 epochs)'))
        plot_histogram.append((AUC_10, f'g={g_value}, (10 epochs)'))
        plt.plot(range(len(mean_frate)), mean_frate, label=f'g={g_value}')

    plt.xlabel('epochs')
    plt.ylabel('Valor medio de FRate')
    plt.title('Media de FRate por epoch para cada gamma')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    # Extraer labels y valores (asegúrate de que los AUC sean floats)
    labels = [lbl for (auc, lbl) in plot_histogram]
    values = [float(auc) for (auc, lbl) in plot_histogram]

    x = np.arange(len(labels))

    # Agrupar por "(n epochs)"
    groups = {}  # {n_epochs: {'x':[], 'y':[]}}
    for i, (lbl, val) in enumerate(zip(labels, values)):
        m = re.search(r'\((\d+)\s*epochs\)', lbl)
        n_epochs = int(m.group(1)) if m else None
        groups.setdefault(n_epochs, {'x': [], 'y': []})
        groups[n_epochs]['x'].append(i)
        groups[n_epochs]['y'].append(val)

    # Marcadores por grupo de epochs
    marker_map = {4: 's', 6: '^', 8: 'x', 10: '*'}  # cuadrado, triángulo, X, estrella
    default_marker = 'o'
    
    # Construir lista de "g=..." únicos SIN usar ellipsis
    unicos = []
    visto = set()
    for s in labels:                             # 'labels' viene de plot_histogram más arriba
        g = re.match(r'(g=[^,]+)', s).group(1)   # captura "g=..."
        if g not in visto:
            visto.add(g)
            unicos.append(g)

    labels = unicos
    x = np.arange(len(labels))  # actualiza el eje X acorde a las nuevas etiquetas
    plt.figure(figsize=(12, 6))
    for k, data in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0])):
        marker = marker_map.get(k, default_marker)
        plt.scatter(range(len(data['x'])), data['y'], marker=marker, s=90, label=f'{k} epochs' if k else 'sin etiqueta')

    # Eje X con las etiquetas completas (incluye g y (n epochs))
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.axhline(y=1.0, linestyle='--', linewidth=2)  # si tus AUC están normalizados
    plt.ylabel('AUC')
    plt.title('Scatter de AUC agrupado por (n epochs)')
    # Leyenda sin duplicados
    handles, texts = plt.gca().get_legend_handles_labels()
    uniq = dict(zip(texts, handles))
    plt.legend(uniq.values(), uniq.keys(), loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_media_frate_forget()