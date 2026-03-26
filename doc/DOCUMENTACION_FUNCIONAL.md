# Documentación Funcional: Proyecto de Machine Unlearning (MUNL)

## 1. Visión General
El proyecto implementa un entorno experimental y framework para investigación de **Machine Unlearning** utilizando PyTorch. Su objetivo principal es entrenar modelos de clasificación (Redes Neuronales Multi-capa) y probar algoritmos para que el modelo "olvide" un subconjunto específico de datos de entrenamiento (`Forget Set`) conservando paralelamente el conocimiento exacto sobre los datos restantes (`Retain Set`).

Para este flujo, se generan conjuntos de datos sintéticos (Espiral, Yin-Yang, Moons) y se evalúan tres etapas en los modelos:
- **Modelo Base (The Oracle)**: Entrenado tradicionalmente con todos los datos sin tener en cuenta procesos perjudiciales.
- **Modelo Base-Line (Gold Standard)**: Entrenado exclusivamente con el `Retain Set` y sin conocer nunca el `Forget Set` (Representando el Unlearning perfecto y más costoso: el reentrenamiento global).
- **Modelo Forget / Unlearned**: Parte del *Modelo Base pre-entrenado* y se le aplica de manera iterativa un proceso de desaprendizaje mediante funciones de pérdida customizadas con penalizaciones de norma euclídea sobre variaciones en los pesos de las capas elegidas.
- (Opcional) **Modelo de Finetuning**: Un enfoque para ajustar adaptaciones adicionales al modelo.

---

## 2. Arquitectura de Archivos y Módulos

El proyecto está claramente dividido entre archivos de 'motor' (`core`) para definir lógica de Deep Learning, y 'ejecutables' (`scripts`) para iterar experimentos de forma paralela.

### 2.1. Librería Core (Modelos, Manejo de Datos y Pérdidas)
- **`models.py`**: Define las arquitecturas base estáticas `SquareClassifier` y `FourLayerClassifier`. Expone métodos críticos para el proceso de Unlearning selectivo para congelar/descongelar capas de red (`unfreeze_last_k_layers`, `freeze_all_except_layer_i`).
- **`data.py`**: Motor de simulación para machine unlearning iterativo. Contiene generadores (`generar_espiral`, `moons`, `yin_yang_disk`). Define matemáticamente particiones adyacentes de "Olvido" (`Forget Set`) y particiones de retención asegurando consistencia matemática. Exporta sus salidas a la carpeta `DataSets/`.
- **`train.py`**: Lógica abstracta de ciclos de entrenamiento para que los scripts la consuman. Incorpora Early Stopping para evitar Overfitting en la base, control de la Custom Loss en `Forget`, e instancia la métrica en cada epoch:
  - `entrenar_modelo_base()` 
  - `entrenar_modelo_base_line()`
  - `entrenar_modelo_forget()` 
  - `entrenar_modelo_finetune()` 
- **`losses.py`**: Implementa `CustomLoss`. Matemáticamente, la pieza clave del R&D unlearning que penaliza el desplazamiento libre de los pesos frente a los del modelo base inicializando un diccionario "snapshot" y computado regularización sobre los tensores gradientes en cada paso de actualización.
- **`metrics.py`**: Evalúa comparativas de Unlearning frente al modelo Gold-Standard (Baseline):
  - `forget_rate`: Utiliza métricas L2 Normalizadas para comparar la discrepancia de probabilidades en predicciones entre ambos sobre el Set de Prueba.
  - `utility_forget_model`: Métrica relativa que devuelve el cociente de la `Precision/Accuracy` de los modelos limitados contra los perfectos.
  - Generación de los 'Mapas de Relevancia' (heatmaps).
- **`viz.py`**: Utilidades dedicadas al procesamiento gráfico. Especialmente la rutina `plot_decision_boundary`, usada para graficar sobre el `Grid 2D` cómo deforman las fronteras los perceptrones durante los epochs de *amnesia selectiva*.
- **`utils.py` y `utility_forget.py`**: Helpers genéricos para crear directorios condicionales, carga de rutas y promediación de series de pandas desde los archivos exportados por experimento.

### 2.2. Flujos de Integración (Scripts de I+D y Lanzadores)
Pensados para acelerar simulaciones empíricas, iteran sobre núcleos usando la API paralela de `joblib`.
- **`training_modelo_base.py` / `_line.py`**: Construye conjuntos iniciales. Repite entrenamientos $N$ veces (`runs`), selecciona el mediano estadístico según `accuracy` y lo promociona como el oráculo a vencer, persistiendo los pesos en  `models/`.
- **`training_modelo_forget.py`**: Punto neurálgico del framework para desaprendizaje. Barre variaciones del hiperparámetro `gamma` (leído dinámicamente de `list_gamma.csv`), aplicando la `CustomLoss` sobre el modelo original reteniendo históricas y guardando CSVs generacionales de efectividad hacia un objetivo dentro de `metrics/`.
- **Post-procesamiento Evaluativo**:
  - `plot_AUC_forget.py`, `plot_media_frate_forget.py` y relacionadas extraen análisis comparativos y gráficos AUC de la carpeta `metrics/` calculando medias y varianzas de múltiples runs.
  - `animacionForget.py`: Rutina para aglutinar estados gráficos y crear timelapses de las fronteras borrándose.

### 2.3. Jupyter Notebooks (Interacción Directa)
- `Entrenamiento_Forget.ipynb` y `PesosCapas.ipynb`: Diseñados para validación rápida en una etapa viva. Se usaron como Sandbox visual y debugeo para comprobar que las congelaciones de gradiente y las curvas se comportasen como en el paper o teoría deseada, sin tener que correr suites paralelas pesadas de consola.

### 2.4. Estructura de Directorios Claves
- `DataSets/`: Archivos base CSV: `train_set.csv`, `test_set.csv`, `forget_set.csv`, `retain_set.csv`, `result.csv`.
- `models/`: Dumps temporales y finales `.pth` organizados jerárquicamente.
- `metrics/`: Contiene resultados analíticos en base a las ejecuciones.
- `img/`: Framebuffers estáticos de fronteras resultantes, alimentan a utilidades como `plot_summary`.

---

## 3. Protocolo de Ejecución: Modo Operacional

Para ser funcionalmente transferible, el uso de las rutinas está condicionado al cumplimiento del pipeline temporal (Dado que es causal y dependiente de resultados anteriores). 

**Paso 1: Set de Datos (Data Bootstrapping)**
Es necesario construir las particiones y topologías deseadas ejecutando los generadores desde `data.py` (comúnmente orquestado desde algún entorno interactivo antes de consolidar con el entorno terminal), garantizando que su Output escriba los 5 ficheros dentro de `DataSets/`.

**Paso 2: Entrenamiento Primordial**
```bash
python training_modelo_base.py <runs> <kernels> <epochs>
python training_modelo_base_line.py <runs> <kernels> <epochs>
```
*Ejemplo:* `python training_modelo_base.py 8 4 100` realizará 8 ejecuciones con 4 procesadores. La operación es persistente y autoseleccionará los modelos robustos en `models/`.

**Paso 3: Unlearning (Testing del olvido)**
Editar `list_gamma.csv` para ajustar los decaimientos/regularizadores de la pérdida (ej: `0.1, 0.5, 1`). Validar configuraciones en script de variables y ejecutar:
```bash
python training_modelo_forget.py <runs> <kernels> <epochs>
```
En un proyecto estabilizado, esto genera un Output asíncrono sobre las métricas que irán volcándose progresivamente bajo los logs de gamas, iteraciones y times-tags.

**Paso 4: Análisis Visual (Review final)**
Tras terminar simulaciones, emplear los scripts de ploteo para recolectar información de `metrics/` y generar gráficos de curva consolidada exportados (e.g. `python plot_AUC_forget.py`).

---

## 4. Requisitos y Entorno Base
El proyecto se aprovisiona desde un ambiente estructurado en `requirements.txt` originado vía Conda (`win-64`).

*Dependencias Vitales:*
- **PyTorch (torch)** para tensores y computación del modelo de auto-diferenciación.
- **Scikit-Learn (sklearn)** para funciones de Preprocesamiento de datasets.
- **Pandas / Numpy** para manipulación de DataFrames estructurales de experimentación.
- **Joblib** para la programación en Paralelo.
- **Matplotlib** de back end de renderizado.

Para habilitar un clon estabilizado:
```bash
conda create --name env_munl --file requirements.txt
conda activate env_munl
```

## 5. Recomendaciones de Escalabilidad (Próximos Pasos Técnicos)
1. **Configuraciones de CLI (Argparse)**: Mapear parámetros del código en duro dentro de los lanzadores (ej: hiperparámetros como el $lr$, el índice de congelación `layer_i` o `patience` del early stopping), de manera parametrizable mediante `sys.argv` o `argparse`.
2. **Orquestador Pipeline**: Integrar el flujo en un meta-script (por ejemplo, `experiment_runner.py`). En este diseño, se debe estructurar que **los modelos Base y Baseline se entrenen una única vez** como punto de partida estático. Esto garantiza reproducibilidad y una comparativa justa y homogénea para todos los experimentos de *forgetting* posteriores. No obstante, para evitar depender de una única configuración inicial y obtener mayor robustez estadística, el orquestador podría configurarse para instanciar varias *seeds* (semillas) de estos modelos iniciales. La premisa es calcular los casos base fijos usando diferentes semillas al principio, y luego reutilizarlos de forma constante para disparar todos los experimentos derivados.
3. **Limpieza de Directorio**: Muchos archivos `.png` o CSVs transitorios que se encuentran adyacentes al código principal que podrían moverse y limitarse estrictamente dentro de sus carpetas output `img/` o `DataSets/`.
