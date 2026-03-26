# Skill: Flujo de Trabajo en Git y Buenas Prácticas de Ingeniería

## 1. Flujo de Trabajo y Versionado (Git)

Toda interacción de desarrollo dentro de este repositorio deberá seguir estrictamente protocolos profesionales de flujo de trabajo colaborativo.

### 1.1. Lectura de Contexto Obligatoria
- **Análisis Previo**: Antes de ejecutar cualquier comando de Git, creación de ramas o mutación de código, es fundamental analizar el estado de todos los ficheros (`git status`), conocer la rama inicial, y planear mentalmente qué partes del código serán impactadas para resolver el requerimiento asignado.
- Abstenerse de tocar por inercia archivos que no guarden relación directa con la tarea.

### 1.2. Estrategia de Ramificación (Branching)
- Jamás desarrollar de manera directa contra `main`, `master` o `develop`.
- Toda alteración requiere la creación y el movimiento a una nueva rama aislada.
- **Convención de Nomenclatura Pura**:
  - `feature/HU-[ID]-descripcion-corta` → Para nuevas funcionalidades.
  - `fix/HU-[ID]-descripcion-corta` → Para resolución de errores y caídas.
  - `chore/descripcion-corta` → Modificaciones operativas menores sin afectación en código de aplicación (documentación interna, variables de SO).
  - `refactor/descripcion-corta` → Transformación estructural interna de código de IA sin añadir features.

### 1.3. Integridad y Commits Atómicos
- **La regla de la Atomicidad**: Cada commit debe empacar un único cambio o unidad lógica coherente de desarrollo. Si una historia de usuario requiere ajustar un parser, cambiar una red neuronal y afinar CSS, eso son, mínimamente, tres commits.
- Se debe evitar empujar en bloques masivos un montón de cambios desconectados bajo mensajes genéricos.
- **Mensajes Semánticos y Claros**: 
  - Usar verbos en tiempo imperativo para el título: *`"Añadir cálculo L2 en el módulo CustomLoss"`*, no `"Añadí"`, ni `"Cambiando"`.
  - En un segundo párrafo, justificar en pocas palabras el *Por qué* del cambio.
  - Establecer obligatoriamente la traza: *"Relacionado con HU-XXXX"*.

### 1.4. Merge y Push
- El código se integra (`merge` / Pull Request) únicamente cuando es estable y cumple los Criterios de Aceptación dictados. No se hace merge de código "a medias" que inhabilite el trabajo de un tercero en la rama de despliegue principal.

---

## 2. Buenas Prácticas Generales de Codificación en el Equipo

Todo el software inyectado en este entorno debe adherirse a directrices de nivel Senior, respetando los consensos de Clean Code:

1. **Simplicidad y Código Limpio:** El código fuente debe ser capaz de explicarse por sí mismo. Nombres de funciones abstractos o crípticos como `var_1` o `do_task()` están prohibidos. Usa comentarios en bloque o documentaciones inline enfocados exclusivamente a documentar "El por qué" de las lógicas densas, complejas o poco intuitivas.
2. **Separación de Responsabilidades y Modularidad (SRP):** Aborrecer archivos monolíticos e inmanteníbles. Segmentar responsabilidades matemáticas/IA, entrada de datos, y rutinas de visualización a módulos distintos. Reutilizar código donde sea viable.
3. **Manejo Razonable de Errores y Entradas:** Toda entrada sensible a fallar debe ser validada o pasada por un bloque seguro. Aplicar jerarquías lógicas de recolección de excepciones limitando caídas silenciosas que imposibilitan la depuración (Debugging). No tragar errores.
4. **Testing Conforme Aplique:** Asegurar siempre un escenario de prueba para que los algoritmos core pasen de forma determinista para la casuística de éxito predefinida y, como mínimo, un caso borde esperado.
5. **No Inventar Requisitos Funcionales:** El software a generar debe estar 100% delimitado a satisfacer el requerimiento documentado explicitado. Evitar la "optimización prematura" y la implementación "para el futuro" de partes no solicitadas aún formalmente por producto.
