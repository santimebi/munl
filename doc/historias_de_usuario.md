# Backlog: Historias de Usuario (Proyecto MUNL)

Este documento ha sido generado mediante la abstracción funcional de los requerimientos y próximos pasos técnicos expuestos en `DOCUMENTACION_FUNCIONAL.md`. Sigue estrictamente la metodología dictada en el workflow de análisis funcional.

---

## Épica 1: Escalabilidad y Automatización del Entorno Operativo

### HU-001: Parametrización de Hiperparámetros vía CLI
**User Story:**  
Como **Investigador de IA**, quiero **poder pasar los hiperparámetros y variables por línea de comandos (CLI)** para poder **lanzar diferentes experimentos variando tasas de aprendizaje o capas sin tener que editar el código fuente.**

**Criterios de Aceptación (AC):**
- [ ] La importación y uso del módulo `argparse` está integrada en los scripts `training_modelo_base.py`, `training_modelo_base_line.py` y `training_modelo_forget.py`.
- [ ] A través de la terminal se pueden sobreescribir las variables esenciales, tales como: `runs`, `kernels`, `epochs`, `lr` (learning rate), `patience` (early stopping) y `layer_i` (índice de capa a descongelar).
- [ ] Opcional/Fallback: Si un usuario ejecuta el script sin argumentos, el script asume unos valores predeterminados seguros (los mismos que existen actualmente en duro) para evitar fallos de ejecución retroactivos.

---

### HU-002: Orquestador Global del Pipeline (`experiment_runner.py`)
**User Story:**  
Como **Arquitecto de Experimentación**, quiero **un meta-script que ejecute de forma orquestada todo el ciclo de vida (Generación -> M. Base -> M. Baseline -> Forget -> Plots)** para **garantizar la total reproducibilidad estadística en una sola ejecución desatendida.**

**Criterios de Aceptación (AC):**
- [ ] Existe un archivo nuevo llamado `experiment_runner.py` capaz de leer una configuración centralizada (e.g. un `config.yaml` o `config.json`).
- [ ] El Orquestador manda a generar los datos o valida que existan en `DataSets/`.
- [ ] **Crucial (Semillas estáticas)**: El orquestador itera y manda a entrenar $M$ semillas para instanciar el Modelo Base y el Modelo Baseline. Esta acción de instanciación sucede estrictamente **una sola vez** por inicio de ciclo.
- [ ] El Orquestador ejecuta subsecuentemente las penalizaciones de Unlearning (Modelo Forget) iterando sobre las configuraciones `gamma`, y se alimenta en cada iteración de las semillas estáticas ya construidas en el punto anterior, sin disparar re-entrenamientos repetitivos.
- [ ] El flujo final dispara sin intervención humana los scripts formales de graficado y almacena resultados.

---

## Épica 2: Clean Code y Salud del Repositorio

### HU-003: Limpieza y Enrutamiento Estricto de Artefactos de Salida
**User Story:**  
Como **Desarrollador General**, quiero **que todas las salidas efímeras (gráficas, CSVs temporales) derivadas de los scripts apunten a carpetas de salida cerradas** para poder **mantener la raíz del proyecto limpia de ficheros transitorios que dificultan la trazabilidad del código.**

**Criterios de Aceptación (AC):**
- [ ] Validar que cualquier salida secundaria formato imagen (`.png`, `.jpg`) producida por funciones de `viz.py`, `animacionForget.py` o los entrenamientos desemboquen siempre dentro de `img/`.
- [ ] Validar que la segregación de datasets o transiciones lógicas de datos generadas se alberguen puramente en `DataSets/`.
- [ ] Garantizar que al iniciar cualquier script formador de datos (generación base o plot), si la estructura de la carpeta requerida (e.g. `img/` o `metrics/`) no existe en la máquina destino, se invoque un bloque `os.makedirs` seguro (`ensure_parent_dir`) evitando crash de rutas.
