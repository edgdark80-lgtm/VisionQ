# VisionQ · Fase III · Guion de la simulación de entrevista

Duración objetivo: 11 min. Presentación: `VisionQ_FaseIII_Presentacion.pptx` (las notas del orador contienen este mismo texto).

## 0–1 min · Problema y valor + stakeholders

**[0:00–0:30] Diapositiva 1 · Portada**

> *Entrevistador:* Bienvenido. Cuéntanos en un minuto qué es VisionQ y qué cambió en esta fase.

Hola, soy Edgar Rene Guardado. Les presento la Fase III de VisionQ, un sistema de inspección visual con IA para una línea de carcasas de aluminio. En la Fase I demostré que vale la pena; en la Fase II, que funciona en un contenedor. Hoy quiero demostrar algo más difícil: que se puede operar, vigilar y auditar, y que cada decisión tiene evidencia. Estos cuatro números resumen la historia, y en los próximos diez minutos les explico de dónde sale cada uno.

**[0:30–1:15] Diapositiva 2 · Problema y valor**

> *Entrevistador:* ¿Qué problema de negocio resuelve y quién tendría que aprobarlo?

El problema: la inspección manual es el último filtro antes del cliente y deja pasar unas 3,600 piezas defectuosas al año; 180 llegan al cliente, 150 PPM, con un costo de 2.4 millones de pesos. El patrocinador es el director de planta; el dueño del proceso, el gerente de calidad; y hay que cuidar a los inspectores, que pasan a ser revisores expertos, a mantenimiento, TI/OT, legal y finanzas. El caso base da un VPN de 3.1 millones y se recupera en un año, y sigue siendo rentable aunque no contemos el ahorro de personal.

## 1–3 min · Solución y arquitectura

**[1:15–2:00] Diapositiva 3 · Solución**

> *Entrevistador:* ¿Cómo decide el sistema? ¿Quién tiene la última palabra?

La solución decide en cuatro pasos. Primero revisa si la foto es buena: exposición, textura y ruido. Luego clasifica seis tipos de defecto con descriptores de textura y una SVM. Si la imagen es dudosa, ajena o de mala calidad, la pieza va a un revisor humano; si no, se rechaza o se retrabaja. Y siempre queda un registro auditable que el revisor confirma o corrige. La IA no sustituye a Calidad: la vuelve consistente y le da evidencia.

**[2:00–2:45] Diapositiva 4 · Arquitectura**

> *Entrevistador:* Muéstrame la arquitectura. ¿Qué agregaste respecto a la versión desplegable?

La arquitectura es un solo contenedor sin privilegios y de solo lectura, con una API FastAPI y dos servicios: visión y predicción de fallas. Lo nuevo en la Fase III está en naranja y verde: un registro de auditoría por cada predicción, métricas en formato Prometheus, y alrededor, la plataforma MLOps: GitHub Actions, MLflow, el registro de imágenes y una compuerta de calidad. La línea punteada es importante: los modelos y la imagen solo cambian por Pull Request.

## 3–5 min · Modelo y resultados

**[2:45–4:00] Diapositiva 5 · Robustez**

> *Entrevistador:* Tu modelo de la Fase II ya tenía 97.7 %. ¿Por qué cambiarlo?

Esta gráfica es la lección central del proyecto. La primera versión tenía 98 % de exactitud en laboratorio pero caía a 27 % con un desenfoque leve. En la Fase II lo corregí con aumento de datos. En la Fase III agregué una regla: ninguna condición de captura puede bajar de 80 %. La versión 2 fallaba en contraste bajo, con 78 %. Probé normalizar el contraste: lo arregló, pero rompió el ruido, y la compuerta lo rechazó. La versión que pasó, 3.0, amplía el aumento de contraste: el peor caso sube a 84 % a cambio de medio punto de exactitud nominal. En planta el riesgo está en la captura, no en el laboratorio.

**[4:00–4:45] Diapositiva 6 · Modelo de fallas**

> *Entrevistador:* ¿Y el modelo de predicción de fallas?

En el modelo de fallas la compuerta encontró algo que la Fase II no vio: el Random Forest a veces bajaba la probabilidad de falla cuando aumentaba el desgaste de la herramienta, en 136 de 200 lecturas que probé. Un técnico nunca le creería a eso. Lo cambié por gradient boosting con restricción monótona: cero violaciones, la precisión sube de 0.88 a 0.95 y las falsas alarmas bajan de 8 a 3, con el mismo recall.

## 5–7 min · MLOps y operación

**[4:45–6:00] Diapositiva 7 · Pipeline**

> *Entrevistador:* Explícame tu pipeline. ¿Cómo sé que realmente se ejecuta?

El pipeline sigue el flujo GitOps: todo cambio entra por Pull Request. La CI corre lint, valida los datos con huellas sha256, ejecuta 68 pruebas, verifica que lo declarado en Git coincida con los artefactos, pasa la compuerta, construye la imagen, hace la prueba de humo y opera el contenedor con tráfico simulado. Los modelos se versionan en MLflow con alias campeón y campeón anterior. Y algo que quiero mostrar: la primera ejecución en GitHub falló. Con solo 30 imágenes, el monitoreo declaró una deriva que no existía. Agregué un tamaño mínimo de muestra y la siguiente ejecución pasó completa. Al fusionar, el entrenamiento continuo reentrenó los modelos en GitHub y obtuvo exactamente las mismas métricas, y el CD publicó la imagen v3.0.0 en el registro de contenedores y la desplegó en staging.

**[6:00–7:00] Diapositiva 8 · Monitoreo**

> *Entrevistador:* Ya está en operación. ¿Cómo sabes que sigue funcionando bien?

Para operar, simulé una lámpara degradada. El modelo no lo notó: la distribución de clases predichas casi no cambió. Pero el monitoreo de entradas sí: intensidad, contraste y ruido en estado crítico, 11 % de piezas a revisión y la concordancia con el revisor en auditoría ciega bajó a 89 %. Con sensores descalibrados pasó lo mismo: la tasa de fallas predichas apenas se movió, pero 59 % de las lecturas quedaron fuera del rango de entrenamiento. Por eso vigilo tres capas: entradas, modelo y personas. Una alerta crítica abre un issue con dueño y runbook; de hecho, el monitoreo programado en GitHub abrió el issue número 2 con esta misma deriva.

**[7:00–7:30] Diapositiva 9 · Auditoría**

> *Entrevistador:* Un cliente reclama por una pieza. ¿Puedes reconstruir qué pasó?

Auditoría: con un identificador de petición reconstruyo la decisión completa: el hash de la imagen, la clase y el motivo, la corrección del revisor, el modelo exacto por su sha256, el run de MLflow, el commit y la huella de los datos. Esto responde la pregunta de un reporte 8D: por qué se aceptó o rechazó una pieza y con qué. Revisando una de estas trazas encontré, además, un error en mi propia métrica de concordancia.

## 7–9 min · Decisiones, optimización y riesgos

**[7:30–8:15] Diapositiva 10 · Optimización**

> *Entrevistador:* ¿Qué optimizaste y con base en qué?

Optimicé con datos, no con intuición. El profiling mostró que el detector de anomalías era un tercio de la latencia: bajé sus árboles a la mitad sin perder detección. La prueba de carga mostró que el boosting competía por hilos en una sola CPU: una variable de entorno bajó el p95 de 43 a 10 milisegundos. Y la utilización en pico es menor a 3 %, así que la GPU que presupuesté en la Fase I para una CNN no hace falta: es un ahorro potencial de 40 mil pesos de CAPEX, que hay que confirmar con una cotización.

**[8:15–9:00] Diapositiva 11 · Decisiones y riesgos**

> *Entrevistador:* ¿Qué decisiones difíciles tomaste y qué riesgos quedan?

Toda decisión tuvo un costo y lo dejo explícito. Usar SVM en vez de CNN me dio velocidad y bajo costo, pero perdí el mapa de calor, y por eso el riesgo de transparencia queda peor que en el plan. Priorizar robustez costó medio punto de exactitud. La monotonía costó una falla por desgaste detectada menos. Y GitOps agrega pasos, pero cada cambio en producción tiene autor, pruebas y vuelta atrás, que ya probé con un simulacro de rollback.

## 9–12 min · Cierre + pregunta

**[9:00–10:00] Diapositiva 12 · Aprendizaje**

> *Entrevistador:* ¿Qué aprendiste? ¿Qué salió mal?

Lo que más me enseñó fue lo que falló: la validación de datos rechazó el dataset por supuestos míos equivocados; la normalización de contraste empeoró el ruido; el Random Forest no era coherente físicamente; mi métrica de concordancia contaba piezas que la IA no decidió; la primera CI dio falsas alarmas; y el CD intentó desplegar una versión que todavía no estaba publicada. Cada error está en la bitácora con su corrección. Para mí esa es la diferencia entre un modelo que funciona y un sistema que se puede operar.

**[10:00–11:00] Diapositiva 13 · Cierre**

> *Entrevistador:* Para cerrar: ¿qué sigue y qué nos preguntarías tú?

Para cerrar: VisionQ ya es operable, trazable y vigilado. Los siguientes pasos son el piloto con imágenes reales de carcasas de aluminio, un servidor de MLflow persistente, firma de imágenes y comparar una CNN ligera en la misma compuerta. Y les dejo una pregunta: si en el piloto la concordancia con el revisor baja de 90 % pero el ROI se mantiene, ¿preferirían pausar la automatización o subir el umbral y aceptar más carga de revisión? Para mí la respuesta la debe dar Calidad con datos, y el sistema ya los genera. Gracias.

## Preguntas técnicas

**1. ¿Por qué una SVM con descriptores de textura y no una CNN, como planteaste en la Fase I?**

Por restricciones y por el tipo de dato. Los defectos de NEU-DET son texturas; 374 descriptores (LBP, GLCM, HOG) con una SVM dan 97 % de exactitud, entrenan en 5 minutos en CPU y responden en ~25 ms sin GPU, en una iMac de 8 GB. El costo es la transparencia: no tengo mapa de calor tipo Grad-CAM, por eso el riesgo R6 empeora. El siguiente paso es meter una CNN ligera a la misma compuerta y decidir con los mismos criterios.

**2. ¿Cómo evitas que el modelo se degrade sin que nadie lo note?**

Monitoreo en tres capas: PSI de entradas (intensidad, contraste, ruido; KS en sensores), PSI de confianza y clase, y concordancia humano–IA en auditoría ciega del 20 %. En la simulación de lámpara degradada la salida casi no cambió (PSI de clase 0.09), pero las entradas dieron PSI de 0.65 a 1.91 y la concordancia bajó a 88.9 %. Las reglas tienen tamaño mínimo de muestra para no dar falsas alarmas.

**3. ¿Qué es exactamente tu compuerta de calidad?**

Un script versionado que compara candidato contra campeón con la misma partición y la misma semilla: F1 mínimo y sin regresión, recall mínimo por clase y brecha entre clases, hold-out externo, detección de entradas ajenas, latencia p95, robustez en 14 perturbaciones y, para fallas, paridad por variante y monotonía. Si falla, la CI se detiene y la promoción queda bloqueada. Rechazó dos candidatos reales.

**4. ¿Cómo versionas datos y modelos?**

Datos con huellas sha256 en un manifiesto que la CI verifica; modelos en MLflow Model Registry con alias champion, candidate y previous-champion, más un registry.json en Git con el sha256 del artefacto desplegado. Cada run guarda commit y huella de datos, y la imagen lleva la etiqueta OCI del commit. Para imágenes propias voluminosas usaría DVC.

**5. ¿Qué significa GitOps en tu proyecto?**

Que el estado deseado de cada entorno vive en Git: deploy/environments/*.yaml declara la imagen y los modelos. Desplegar o hacer rollback es abrir un PR; la CI corre gitops_check y falla si Git y los artefactos no coinciden. En el simulacro de rollback el chequeo detectó la inconsistencia hasta que el PR la corrigió.

**6. ¿Cómo mediste latencia y qué optimizaste?**

Profiling en proceso y prueba de carga contra el contenedor con 1 vCPU, 200 peticiones, dos rondas alternando versiones en la misma máquina. El IsolationForest era 8 de 25 ms: bajé a 100 árboles sin perder detección. El boosting tenía sobresuscripción de hilos OpenMP: OMP_NUM_THREADS=1 bajó el p95 de fallas de 43 a 10 ms.

**7. ¿Por qué no usar solo exactitud para el modelo de fallas?**

Porque solo 3.4 % son fallas: exactitud alta no dice nada. Uso PR-AUC, precisión y recall con un umbral elegido en validación, y miro el recall por modo de falla: el modelo detecta casi todas las fallas físicas, pero las aleatorias (RNF) no son predecibles y las de desgaste son difíciles; para eso la API devuelve indicadores por reglas físicas.

**8. ¿Qué harías distinto con más tiempo?**

Probar con imágenes reales de la planta antes de tocar el CAPEX; servidor MLflow persistente y tablero en Grafana; firma de imágenes y SBOM; y una CNN ligera con mapa de calor evaluada en la misma compuerta.

## Preguntas de gestión

**1. ¿El proyecto sigue siendo rentable con lo que mediste?**

Con captura nominal el recall proxy (97.2 %) cumple el objetivo de la Fase I. El riesgo es la captura: con lámpara degradada el recall efectivo baja a 87.3 %, cerca del punto de equilibrio de 85.9 %. Por eso el monitoreo es parte del caso de negocio: detectar la deriva en un día y no en cuatro semanas evita ≈ $97,600 por evento, casi el presupuesto anual de MLOps.

**2. ¿Quién aprueba promover un modelo o cambiar un umbral?**

El dueño del modelo (líder de IA) aprueba promociones y rollbacks; Calidad aprueba cambios de umbral porque mueven el balance entre escapes y carga del revisor; MLOps ejecuta. Todo pasa por PR con CODEOWNERS. Está en la matriz RACI del Excel.

**3. ¿Cómo manejas el riesgo de que los revisores confíen ciegamente en la IA?**

Con auditoría ciega: 20 % de las decisiones automáticas se revisan sin que el revisor vea la predicción, y la concordancia tiene alerta por debajo de 90 %. Además roto revisores y reviso las trazas de los desacuerdos cada semana.

**4. ¿Qué pasa con las personas que hoy inspeccionan?**

El plan de la Fase I no tiene despidos: tres pasan a vacantes de técnico de calidad y tres se vuelven revisores expertos. El caso es rentable aun con cero ahorro de personal (ROI 95.7 %), así que la decisión no depende de recortar gente.

**5. ¿Cuánto cuesta operar la plataforma?**

GitHub Actions es gratuito en un repositorio público y el staging en Cloud Run cabe en el nivel gratuito; estimo unos $4,300 MXN al año con un servidor MLflow pequeño, frente a $96,000 presupuestados. Recomiendo conservar el presupuesto hasta medir el tráfico real del piloto.

**6. ¿Cómo escalaría el equipo a más líneas?**

El pipeline es el mismo; cambia la cantidad de monitoreo. Estimo pasar de 3.85 FTE por línea en el piloto a 1.75 FTE por línea con diez líneas, con un equipo de plataforma que atiende varias líneas.

**7. ¿Cómo usaste IA generativa en el proyecto?**

Como acelerador para código, ejecución de experimentos y redacción, con control humano: las cifras salen de logs y reportes del repositorio, los commits declaran la coautoría y las decisiones de promoción las aprueba el dueño del modelo. Es la misma práctica documentada en la Fase I.
