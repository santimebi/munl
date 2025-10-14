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
        plot_histogram.append((np.trapezoid(mean_frate), 'finetunning_layer_i'))
        plt.plot(range(len(mean_frate)), mean_frate, label='finetunning_layer_i (media)')

    # Procesar y añadir al plot los archivos finetunning_
    if finetunning_other_files:
        data = []
        for file in finetunning_other_files:
            df = pd.read_csv(file)
            data.append(df['FRate'].values)
        arr = np.array(data)
        mean_frate = np.mean(arr, axis=0)
        plot_histogram.append((np.trapezoid(mean_frate), 'finetunning'))
        plt.plot(range(len(mean_frate)), mean_frate, label='finetunning (media)')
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
        plot_histogram.append((np.trapezoid(mean_frate), f'g={g_value}'))
        plt.plot(range(len(mean_frate)), mean_frate, label=f'g={g_value}')

    plt.xlabel('epochs')
    plt.ylabel('Valor medio de FRate')
    plt.title('Media de FRate por epoch para cada gamma')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    # plot_histogram = [(auc_float, 'label'), ...]
    labels = [lbl for (_, lbl) in plot_histogram]
    values = [auc for (auc, _) in plot_histogram]

    plt.figure(figsize=(10,6))
    x = np.arange(len(labels))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('AUC FRate')
    plt.title('Comparativa de AUC (FRate vs epochs)')
    plt.tight_layout()
    for i, v in enumerate(values):
        plt.text(x[i], v + 0.01 * max(values), f'{v:.4f}', ha='center', va='bottom', fontsize=10)
    plt.show()

if __name__ == "__main__":
    plot_media_frate_forget()