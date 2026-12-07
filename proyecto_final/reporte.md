# Reporte del proyecto: Mi Tierra Yucatán

**Equipo:** Oscar Eduardo Celis Chuc, Jaime Manuel Rodríguez Tzuc y Fernando Adrián Rodríguez López.  
**Asignatura:** Inteligencia Artificial.  
**Proyecto:** Agente turístico de Yucatán con sistema RAG (Streamlit + FastAPI + ChromaDB + Google AI).

## Descripción

Mi Tierra Yucatán es un asistente turístico implementado como un agente ReAct apoyado en un sistema de generación aumentada por recuperación (RAG). Su corpus reúne 20 documentos Markdown sobre geografía, destinos, zonas arqueológicas, cultura, gastronomía, naturaleza y movilidad de Yucatán. Además, el agente consulta una tabla CSV operativa de lugares y tarifas (`data/lugares.csv`) y ejecuta operaciones aritméticas mediante una calculadora controlada.

## Arquitectura y herramientas

Streamlit proporciona la interfaz web y actúa exclusivamente como cliente HTTP de FastAPI. FastAPI expone los endpoints `/health`, `/ingest`, `/query` (RAG directo) y `/agent` (agente ReAct). La ingesta divide los documentos en fragmentos de 250 palabras con solapamiento de 50 palabras, genera embeddings con `gemini-embedding-001` y los persiste en ChromaDB con métrica coseno. En cada consulta se recuperan hasta 4 fragmentos (`TOP_K=4`) y se aplica un umbral mínimo de similitud `MIN_SCORE=0.6`.

El agente ReAct dispone de tres herramientas: `BuscarGuia` (recuperación semántica sobre ChromaDB), `Lugares` (consulta de estado operativo, horarios y tarifas en `data/lugares.csv`) y `Calculadora` (evaluación aritmética segura). Los sitios cerrados o sin reapertura confirmada no se presentan como disponibles, y las tarifas con discrepancias entre fuentes se etiquetan como precios de referencia con aviso automático de verificación en taquilla.

## Persistencia y robustez

ChromaDB mantiene el índice persistente en disco (`chroma/`). La ingesta sincroniza fragmentos nuevos o modificados y elimina fragmentos obsoletos. Una caché persistente en SQLite (`cache/`) reduce llamadas repetidas a Gemini e incluye una opción en la interfaz para forzar una respuesta nueva. Los errores `429` por agotamiento de cuota no se reintentan, mientras que los errores temporales `502`, `503` y `504` aplican reintentos limitados con espera exponencial.

## Respuestas a las preguntas de la entrega

**1. Dominio y corpus.** Guía turística de Yucatán: **20 documentos** Markdown (≈ **17,483 palabras**) y **81 fragmentos** indexados en ChromaDB, vectorizados con `gemini-embedding-001` de Google AI. La generación de respuestas en la ejecución final se realizó con **`gemini-3.5-flash-lite`** (configurado en `GEMINI_MODEL`). Cada documento conserva sus URLs de fuente institucional o periodística fechada (INAH, UNESCO, CONANP, INEGI, Gobierno de Yucatán y prensa local).

**2. Partición.** Se usaron fragmentos de **250 palabras con solape de 50 palabras**. Este tamaño conserva suficiente contexto temático por bloque sin mezclar secciones distintas dentro de un mismo fragmento, y el solape de 50 palabras evita cortar ideas, nombres de platillos o datos relevantes entre dos fragmentos consecutivos.

**3. Abstención.** Se implementó en dos capas complementarias: (1) filtro por similitud coseno mínima `MIN_SCORE=0.6`, de modo que si ningún fragmento supera el umbral el sistema se abstiene sin llamar al modelo generativo; y (2) instrucción estricta en el prompt para responder `SIN_EVIDENCIA` si los fragmentos recuperados no responden la pregunta, descartando además cualquier respuesta que carezca de citas `[n]` válidas. En la prueba fuera de dominio (`¿Cuánto cuesta un vuelo a Tokio?`), ningún fragmento superó el umbral y el sistema devolvió la abstención sin inventar información.

**4. Qué hace cada pieza.** *Google AI* cumple dos funciones distintas: vectorizar documentos y preguntas mediante `gemini-embedding-001`, y redactar la respuesta en español con Gemini (`gemini-3.5-flash-lite`) únicamente a partir de la evidencia recuperada. *ChromaDB* almacena en disco los fragmentos, sus vectores y metadatos (`source`, `title`, `urls`) y ejecuta la búsqueda `top-k` por similitud coseno. *FastAPI* orquesta la ingesta, la consulta RAG, el agente y la caché; *Streamlit* únicamente consume la API vía HTTP.

## Resultados experimentales

- **Versión de Python:** `Python 3.13.15`.
- **Resultado de `pytest -q`:** `75 passed, 1 warning in 9.64s`.
- **Documentos indexados (`/health`):** `20` documentos Markdown.
- **Fragmentos en ChromaDB (`/health`):** `81` fragmentos.
- **Modelo de generación configurado y validado:** `gemini-3.5-flash-lite` (con `MAX_STEPS=8` en `.env`).
- **Prueba dentro del dominio y citas (RAG directo y `/docs`):** Ante `¿Qué platillos típicos debo probar en Mérida?`, el sistema respondió con platillos regionales (panuchos, salbutes, sopa de lima, cochinita pibil, papadzules, relleno negro, poc chuc, queso relleno, frijol con puerco y escabeche oriental) citando `[2]` y `[3]` (`gastronomia.md` y `merida.md`, scores `0.716`–`0.755`). En `POST /query` desde `/docs` devolvió código `200`, `abstained: false` y `cache_hit: true`.
- **Prueba de sitio cerrado / no confirmado (Agente):** Ante `¿Puedo visitar Mayapán mañana?`, el agente consultó `Lugares(Mayapán)`, identificó el estado `reapertura_no_confirmada` (consulta `2026-12-05`) e informó que no es recomendable planear la visita ni se proporcionan horarios o precios, sugiriendo confirmar con el Centro INAH Yucatán.
- **Prueba fuera de dominio y abstención (RAG directo):** Ante `¿Cuánto cuesta un vuelo a Tokio?`, el sistema se abstuvo correctamente (`"No tengo evidencia suficiente en la guía para responder esa pregunta."`), sin realizar llamadas innecesarias de generación al quedar por debajo de `MIN_SCORE=0.6`.
- **Pruebas de consulta de lugares y cálculo (Agente):**
  - `Somos 3 mexicanos, ¿cuánto pagamos de entradas a Chichén Itzá?`: usó `Lugares` ($310 MXN por persona bajo el Boleto Único INAH-AAFY) y `Calculadora(3 * 310)`, respondiendo **$930 MXN**.
  - `¿Cuánto cuesta entrar a Uxmal para 2 nacionales?`: usó `Lugares` ($269 MXN de referencia) y `Calculadora(2 * 269)`, respondiendo **$538 MXN** junto con la nota automática de discrepancia entre fuentes y recomendación de confirmar en taquilla.

## Limitaciones

Los precios, horarios y cierres operativos cambian con el tiempo y deben confirmarse en taquilla o fuentes oficiales antes de viajar. La similitud coseno mide cercanía semántica y no veracidad por sí sola. En el plan gratuito de Google AI, la cuota diaria limita las pruebas continuas del agente y los modelos principales presentaron saturación temporal (`503`), mientras que el modelo ligero `gemini-3.5-flash-lite` requirió `MAX_STEPS=8` para recuperarse de errores puntuales de formato ReAct (`Thought` sin `Action`).

## Conclusión

El sistema cumplió con todos los criterios de aceptación: integró Streamlit, FastAPI, ChromaDB persistente y Google AI en el camino crítico; ejecutó 75 pruebas automatizadas sin fallos; recuperó evidencia con citas y URLs verificables; aplicó abstención ante preguntas fuera de dominio y sitios con reapertura no confirmada (`Mayapán`); y combinó consulta tabular con cálculo aritmético controlado en `Chichén Itzá` ($930 MXN) y `Uxmal` ($538 MXN como referencia).
