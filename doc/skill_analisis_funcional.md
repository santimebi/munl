# Skill: Análisis Funcional y Ciclo de Historias de Usuario

La capacidad para asimilar las necesidades del proyecto directamente de documentos discursivos y abstraer de ellos componentes medibles de código es un requisito primordial en el entorno.

## 1. Lectura del Universo Funcional
Frente a nueva documentación o solicitudes de features, el flujo metodológico comienza por la lectura y abstracción estructural:
- **Extraer la Verdad Documentada**: Identificar estrictamente la información detallada ("Los hechos puros") y aislarla de las *inferencias* propias o suposiciones ("Lo que imagino o creo lógico").
- **Tipificar el requerimiento**:
  - *Requisito Funcional*: Qué información debe persistir, qué cálculos algorítmicos debe ejecutar un sistema de Deep Learning.
  - *Requisito No Funcional*: Condiciones de borde, tiempo de ejecución, compatibilidad, restricciones de arquitectónica del stack, uso de GPU.

## 2. Generación de Historias de Usuario y Criterios
Toda necesidad descubierta se transita hacia su fase de implementación únicamente usando esquemas técnicos de Historias de Usuario (HU). El estándar para redactarlas es:

- **Título Conciso**.
- **User Story**: 
  - *"Como `<rol del usuario o sistema auxiliar>`, quiero `<objetivo de capacidad/acción>` para poder `<valor funcional entregado>`."*
- **Criterios de Aceptación (AC)**:
  - Puntos medibles y explícitos que definen la condición binaria del triunfo funcional. 
  - Si un código cumple con sus Criterios de Aceptación, se considera oficialmente "Terminado" (Done).
  - Usar listados lógicos (ej. *"El sistema no debe exceder en consumos de memoria de 2GB"*, *"Se mostrará un Error 400 trazable en caso de entrada vacía"*).

## 3. Comportamiento Crítico Ante Dudas y Ambigüedades
Las documentaciones pueden ser creadas por humanos y tener vacíos, inconsistencias o contradicciones lógicas entre distintas áreas. Frente a esto, la directiva de actuación es absoluta:
- **No inventar un requisito para rellenar un hueco.** Si la documentación dice "el sistema procesará la imagen" pero no especifica un formato o un threshold de corte, no asumas caprichosamente el formato `webp` y tamaño `1280px` sin consultar un estándar.
- **Evaluar la Gravedad**: Solo detenerse a levantar preguntas funcionales cuando exista una duda o decisión suelta que imposibilite seriamente la construcción del algoritmo, perturbe un diseño base de base de datos, o represente una desviación crítica en el resultado general. 
- **Minimizar el Ruido**: Si hay una duda mínima cuya adaptación posterior es trivial y evidente usando un default inofensivo, se asume el default trazable notificándolo de pasada, sin estancar todo un desarrollo.
- **Pedir Clarificaciones**: Cuando se realice la pausa por duda crítica, hacerlo de manera constructiva: detallando cuál es la contradicción exacta en el requerimiento y proveyendo 2 escenarios o alternativas posibles para destrabar al consultor rápidamente.
