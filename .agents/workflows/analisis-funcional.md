---
description: Proceso estandarizado de análisis funcional y generación de Historias de Usuario
---
# Skill: Análisis Funcional y Ciclo de Historias de Usuario

## Pasos a seguir al enfrentarse a un requerimiento:
1. **Lectura Completa y Crítica**: Extraer lo que es puramente verdad documentada. Separa terminantemente los "Hechos comprobables" definidos por el cliente/negocio, de tus propias suposiciones subjetivas sobre la implementación.
2. **Tipificación Sistemática**:
   - *Funcionales*: Qué hace el algoritmo a nivel conductual.
   - *No Funcionales*: Qué rendimiento, memoria o stack debe cumplir.
3. **Resolución Analítica de Ambigüedades**:
   - Bloqueo Activo: No inventes requerimientos para encubrir la falta de detalles graves en un documento (e.g. decidir asincronía si requiere alta concurrencia pero el documento no lo dice de manera tajante). Pregunta al usuario con 2 alternativas concretas recomendadas.
   - Agilidad: Dudas microscópicas o inofensivas deben asumirse bajo estándar de facto para evadir frenos. Avísalo en la nota de salida, pero no preguntes bloqueando.
4. **Conversión a Historias de Usuario (HU) Trazables**:
   - Transita y documenta el pedido usando la nomenclatura: *"Como `<rol>`, quiero `<operación>` para poder `<ganancia del sistema>`."*
5. **Redacción de Criterios de Aceptación (AC)**:
   - Emitir siempre una lista precisa, medible de manera binaria (cumple / no cumple) que sirva de acta de defunción a la tarea ("Definition of Done").
