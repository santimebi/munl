---
description: Flujo de trabajo en Git y convenciones de Clean Code para desarrollo
---
# Skill: Flujo de Trabajo en Git y Buenas Prácticas de Ingeniería

## Pasos a seguir para el flujo de trabajo:
1. **Analizar Contexto (Obligatorio)**: Antes de desarrollar cualquier componente o usar git, analiza visualmente el estado de todos los ficheros (`git status`), comprende exactamente la rama inicial, y planifica de manera lógica tu aproximación al problema asignado.
2. **Crear Rama Aislada**: Toda alteración requiere moverse y generarse desde una rama aislada utilizando las nomenclaturas:
   - `feature/HU-[ID]-descripcion-corta` (Nuevas funcionalidades)
   - `fix/HU-[ID]-descripcion-corta` (Resolución de errores rápidos/críticos)
   - `chore/descripcion-corta` (Modificaciones operativas de infraestructura menores)
   - `refactor/descripcion-corta` (Transformación sin alterar los resultados formales)
3. **Desarrollo y Buenas Prácticas (Clean Code)**:
   - Código auto-descriptivo con una arquitectura altamente cohesiva y bajo acoplamiento.
   - Puntos de entrada deben validar los tipos y el estado íntegro de los datos, manejar los errores por jerarquías racionales sin ser tragados por silenciamientos.
   - Creación de testeos y aserciones atómicas siempre que afecten al core (CustomLoss, Funciones métricas).
   - REGLA DE ORO: No programes ni inventes features colaterales sin el beneplácito del documento funcional.
4. **Commits Atómicos y Estructurados**: Cada paso lógico consolidado debe llevar a un Commit con un título imperativo: "Añadir X función" (nunca "Añadí X" ni "Corriendo Y"). Explícito en detallar la vinculación `relacionado a HU-[xx]`. No hagas un commit gigante para cambios no entrelazados.
5. **Integración**: Terminado este ciclo, valida la estabilidad local para ofrecer el código final al despliegue.
