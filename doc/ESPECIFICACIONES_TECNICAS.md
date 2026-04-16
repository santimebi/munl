# Especificaciones Técnicas y Arquitectónicas (MUNL)

Este documento resuelve las ambigüedades funcionales proveyendo los datos exactos del motor de Deep Learning subyacente. Su objetivo es certificar el diseño de "caja limpia" (clean-room design) para que cualquier sistema o desarrollador pueda replicar desde cero la estructura sin inferir topologías o configuraciones numéricas.

---

## 1. Topologías de Redes Neuronales Implementadas
El framework provee dos arquitecturas Fully Connected Lineales de clasificación en PyTorch (resolviendo outputs para $K=2$ clases u objetivos espaciales 2D de entrada).

### 1.1 Modelo `FourLayerClassifier` (Topología por Defecto)
Es la red en embudo predeterminada para el *Machine Unlearning*.
* **Entrada**: 2 características (ej. coordenadas X,Y).
* **Capas Ocultas**:
  * `FC1`: (2 → 128 neuronas), Activación: **ReLU**, `Dropout` = 0.3
  * `FC2`: (128 → 64 neuronas), Activación: **ReLU**, `Dropout` = 0.3
  * `FC3`: (64 → 32 neuronas), Activación: **ReLU**
  * `FC4`: (32 → 16 neuronas), Activación: **ReLU**
* **Salida**: `Out` (16 → 2), No tiene activación propia (logits nativos para inyectar al `CrossEntropyLoss`).

### 1.2 Modelo `SquareClassifier` (Topología Base Extendida)
Opción más ancha sin embudo tan agudo.
* **Entrada**: 2 características.
* **Capas Ocultas**:
  * `FC1`: (2 → 64), Activación: ReLU, Dropout = 0.2
  * `FC2`: (64 → 64), Activación: ReLU, Dropout = 0.3
  * `FC3` y `FC4`: (64 → 64), Activación: ReLU cada una.
  * `FC5`: (64 → 64), Activación: ReLU, Dropout = 0.4 (Nota en código original el Dropout va encima de la cuarta capa).
* **Salida**: `Out` (64 → 2).

---

## 2. Generación de Datos Sintéticos (Simuladores Espaciales)
El framework usa por defecto algoritmos estandarizados basados en Sklearn o simulaciones custom, manteniendo variables matemáticas fijas.

1. **Dataset Espiral**: $N=1200$, $\lambda=1.8$. Escalado final normalizado al intervalo $[-1, 1]$.
2. **Dataset Moons**: Generado por `datasets.make_moons` de Sklearn con $N_{samples}=1000$ y ruido estadístico de $\epsilon=0.05$.
3. **Dataset Yin-Yang**: $N_{samples}=1000$, con discos y contornos delimitados basados en los algoritmos estocásticos convencionales de Theano.
4. **Validación General**: Para todos los sets base operamos un `test_size=0.20` del conjunto total estratificando por su etiqueta ("label") garantizando balanceo asimétrico. El *Forget Set* (las particiones de amnesia) se diseñan usualmente cogiendo en torno a un $30\%$ de densidad (`target_frac=0.30`) y se aglutinan en una zona concentrada (no aleatoria) del espacio vectorial.

---

## 3. Optimizadores y Parámetros Estándar (Hiperparámetros)
Todos los motores de optimización delegan la gradiente estocástica a **Adam**, sin estabilizador ni Scheduler explícitos por defecto.

* **Entrenamiento Base (`entrenar_modelo_base` / `_line`)**:
  * Algoritmo Optimizador: `Adam`
  * Learning Rate ($lr$): $0.01$ por defecto (fuerte impacto).
  * Batch Size (Lotes): $32$.
  * Límite de Épocas: $400$.
  * Early Stopping de Seguridad: Monitorización en `val_loss`. Paciencia = 50 épocas sin mejora de $1e-10$. Corta la sobreoptimización inútil.
  * Loss predeterminada: `CrossEntropyLoss`.

---

## 4. El Mecanismo Crítico de "Unlearning" (Forget Loop)

La función de Forget es altamente específica y es el núcleo del proyecto.

### A. Lógica de Aislamiento de Capas (`layer_i`)
Al iniciar la curva de Unlearning, el sistema ejecuta **aislamiento**. Congela (requires_grad = False) por defecto TODA LA RED, desactivando el retroceso del tensor sobre la memoria profunda, y solo deja descongeladas las capas en base al array `$layer\_i$` (e.g. `[1]` que en orden lineal de indexación activa gradientes en estructuras intermedias según la llamada).

### B. El Flujo de Minimización Confusivo 
Durante las de 100 épocas de olvido a un learning rate más pequeño ($lr=0.005$), el optimizador `Adam` evalúa **EXCLUSIVAMENTE datos del `Retain Set` en este ciclo principal**. 
*El modelo no vuelve a ver nunca durante la llamada de olvido el Dataset original del Forget Set, sino que altera sus pesos evaluando el impacto colateral al readaptarse en el Retain.*

### C. La Ecuación Matemática (CustomLoss)
Se emplea una penalización basada en un anclaje. El código instancia un "Snapshot" `w0` que clona los pesos del modelo original, y restringe el alejamiento de los gradientes sobre los modificables. **Atención a LLM/Agentes reproductores:** La penalización se computa EXCLUSIVAMENTE sobre las matrices de pesos (`only_weights=True`), ignorando los sesgos (`bias`), lo cual es vital para replicar los resultados empíricos exactos del paper/experimento original.

>  $Loss_{Total} = Loss_{CE}(Y, \hat{Y}) \, + \, c \cdot \exp\Big(-\big( ||\Delta\theta||_2 + \beta \big)^\gamma\Big)$

* Donde $Loss_{CE}$ es la Pérdida Cruzada tradicional calculada sobre las etiquetas conocidas actuales del Retain Set.
* $||\Delta\theta||_2$ representa la suma cuadrática L2 euclidiana entre los tensores de pesos (sin bias) de entrenamiento en tiempo real frente al snapshot originario. 
* Constantes: $\beta = 1e-3$ (preventor de división cero / estabilidad) y $c$ se escala.
* Efecto: A medida que los pesos intentan alejarse de los recuerdos base empujados por la entropía, son elásticamente castigados, forzando a la red a encontrar un punto estable de alta utilidad sin deformar la capa seleccionada de forma destructiva.

---

## 5. Formulación de las Métricas de Evaluación (Metrics)
Para que un sistema autónomo pueda emular la etapa de analítica e inferir validez, debe implementar las métricas propietarias definidas en `metrics.py` con sus ecuaciones exactas:

* **Forget Rate (`forget_rate`)**: Mide el alejamiento probabilístico. Compara las probabilidades Softmax de salida del Modelo Baseline ($P_B$) y el Modelo Forgetting ($P_F$) evaluadas en inferencia sobre el tensor completo de Test ($X$).
  > $\text{Forget Rate} = 1 - \frac{\text{mean}(\lVert P_B - P_F \rVert_2)}{\sqrt{2}}$
* **Utilidad del Modelo (`utility_forget_model`)**: Es el ratio continuo de Precisión Global (*Accuracy*) entre las predicciones finales (argmax) de ambos modelos.
  > $\text{Utility} = \begin{cases} \frac{\text{Acc}_F}{\text{Acc}_B} & \text{si } \text{Acc}_B > 0 \\ \infty & \text{en otro caso} \end{cases}$
