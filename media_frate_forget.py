import pandas as pd
import glob
import numpy as np
import re

# Buscar todos los archivos CSV en la carpeta metrics/forget
csv_files = glob.glob('metrics/forget/*.csv')

# Agrupar archivos por valor de g extraído del nombre
g_groups = {}
for file in csv_files:
    match = re.search(r'g([\d\.]+)_', file)
    if match:
        g_value = match.group(1)
        g_groups.setdefault(g_value, []).append(file)

for g_value, files in g_groups.items():
    data = []
    for file in files:
        df = pd.read_csv(file)
        data.append(df['FRate'].values)
    arr = np.array(data)
    mean_frate = np.mean(arr, axis=0)
    print(f'--- Media de FRate para g={g_value} ---')
    for i, val in enumerate(mean_frate):
        print(f'Posición {i}: {val}')
