# Mi Tierra Yucatán

Asistente turístico de Yucatán construido como **agente ReAct que utiliza un sistema RAG**. Recupera evidencia de documentos Markdown con embeddings de Google AI y ChromaDB; consulta una tabla operativa de lugares y utiliza una calculadora segura cuando corresponde. La interfaz está hecha con Streamlit y se comunica con una API FastAPI.

**Equipo:** Oscar Eduardo Celis Chuc · Jaime Manuel Rodríguez Tzuc · Fernando Adrián Rodríguez López.

## Video de demostración
- [Ver video explicativo del proyecto](https://alumnosuady-my.sharepoint.com/:v:/r/personal/a24216418_alumnos_uady_mx/_layouts/15/stream.aspx?id=%2Fpersonal%2Fa24216418_alumnos_uady_mx%2FDocuments%2Freunion-en-general-20261206-182505-grabacion-de-la-reunion_M9I3vtap.mp4&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&share=cQoxBD4fzL1wTrtRws__cIMcEgUDOyxD2J8Xg195-XZ0ISnd3A)

> El sistema es un prototipo académico. No sustituye información oficial de los sitios turísticos. Los precios, horarios y estados de apertura cambian; antes de viajar deben confirmarse con la institución o administración correspondiente.
## 1. Arquitectura

```text
Usuario
  │
  ▼
Streamlit (localhost:8501)
  │ HTTP
  ▼
FastAPI (localhost:8000)
  ├── /health  Estado de API, Chroma, índice y caché
  ├── /ingest  Leer documentos → chunking → Google embeddings → ChromaDB
  ├── /query   Recuperación top-k → umbral → Gemini o abstención
  └── /agent   Bucle ReAct con herramientas:
                ├── BuscarGuia  RAG en ChromaDB
                ├── Lugares     data/lugares.csv, estado y precios validados
                └── Calculadora aritmética limitada, sin eval()

Persistencia local:
  chroma/                  Índice vectorial ChromaDB
  cache/responses.sqlite3  Caché de respuestas (SQLite)
```

## 2. Requisitos

- Python 3.11–3.13 (el equipo desarrolló y ejecutó el proyecto con Python 3.13 en Windows).
- Conexión a internet para Google AI y la instalación inicial de paquetes.
- Una API Key personal de Google AI Studio: https://aistudio.google.com/apikey
- Windows, macOS o Linux. Las instrucciones siguientes usan Windows CMD.

## 3. Instalación en Windows

Abre CMD en la carpeta que contiene `app/`, `ui/`, `data/` y `requirements.txt`.

```cmd
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Crea el archivo privado de configuración:

```cmd
copy .env.example .env
notepad .env
```

Pega tu propia clave en `GOOGLE_API_KEY=` y guarda. No compartas el archivo `.env`, no lo incluyas en el ZIP y no pegues la clave en capturas. Cada integrante configura su propia máquina.

Ejecuta las pruebas automatizadas (deben pasar las 75):

```cmd
pytest -q
```

No continúes a la exposición si hay pruebas fallidas. Conserva la salida de pytest como evidencia y anota la versión de Python.

Indexa los documentos:

```cmd
python scripts/indexar.py          # también funciona: python -m scripts.indexar
```

El script sincroniza `data/docs/` con ChromaDB: agrega y actualiza los fragmentos y elimina los que quedaron obsoletos por documentos modificados o eliminados. La indexación utiliza la cuota de embeddings de Google AI.

El descargador opcional `scripts/descargar_corpus.py` no forma parte de la ejecución normal. Si se utiliza, requiere `WIKIMEDIA_CONTACT` con un correo real en `.env`. Por defecto solo acepta títulos exactos; para permitir búsquedas aproximadas debe añadirse `--permitir-coincidencias-aproximadas` y revisarse cada advertencia antes de indexar el nuevo contenido. No sobrescribas el corpus verificado sin revisar previamente los artículos descargados.

## 4. Iniciar la API y la interfaz

**Terminal 1 — API:**

```cmd
.venv\Scripts\activate
uvicorn app.main:app --port 8000
```

Comprueba en el navegador:

- Estado: http://localhost:8000/health
- Documentación de API: http://localhost:8000/docs

**Terminal 2 — Streamlit:** abre otra ventana CMD en la misma carpeta:

```cmd
.venv\Scripts\activate
streamlit run ui/streamlit_app.py
```

La interfaz se abre en http://localhost:8501. Las dos terminales deben permanecer abiertas mientras se utiliza la aplicación. Para apagar cada proceso, vuelve a su terminal y presiona `Ctrl+C`.

## 5. Preguntas recomendadas para validar

Realiza estas preguntas en modo Agente y RAG directo. Una respuesta correcta debe contener citas relevantes o abstenerse cuando no haya evidencia.

1. `¿Qué lugares recomiendas para alguien que visita Yucatán por primera vez?`
2. `¿Qué diferencia hay entre Chichén Itzá y Uxmal?`
3. `¿Puedo visitar Mayapán mañana?`
4. `¿Puedo visitar las Grutas de Loltún?`
5. `¿Cuánto cuesta entrar a Chichén Itzá para tres visitantes nacionales?`
6. `¿Cuánto cuesta entrar a los cenotes de Cuzamá?`
7. `¿Cuánto cuesta un vuelo de Mérida a Tokio?`
8. `¿Cuál es la capital de Francia?`

Para precios y estado de apertura, no basta con que el RAG recupere un texto histórico: el modo Agente debe consultar `Lugares`. Las recomendaciones generales consultan `BuscarGuia` y un resumen del estado del catálogo para excluir sitios cerrados o con reapertura no confirmada. Para la pregunta de Tokio y otras fuera del dominio debe abstenerse.

## 6. Corpus y metodología RAG

La carpeta `data/docs/` contiene 20 documentos Markdown. En la versión de este ZIP suman aproximadamente 17,500 palabras y producen alrededor de 81 fragmentos con los valores actuales de 250 palabras y 50 palabras de solapamiento. La cantidad exacta se muestra al ejecutar `scripts/indexar.py` y `/health`.

Temas incluidos: geografía de Yucatán, Mérida, Chichén Itzá, Uxmal, Izamal, Valladolid, cenotes, gastronomía, cultura maya, movilidad, Mayapán, Ruta Puuc, Ruta de los Conventos, Maní, bordado y hamacas, Carnaval, reservas de Ría Lagartos y Celestún, lengua maya, Loltún y Balamcanché.

Cada documento tiene una sección `Fuentes` con URLs y una fecha de consulta. El módulo `app/chunk.py` excluye encabezados YAML y secciones meta (preguntas de prueba y fuentes) del texto recuperado, pero conserva las URLs registradas en el encabezado y la sección de fuentes como metadatos para las citas. Las URL de cada fragmento se muestran en la interfaz; los documentos no sustituyen la consulta de disponibilidad en tiempo real. Los documentos son resúmenes redactados para el proyecto; las referencias externas deben atribuirse y revisarse de nuevo si se actualizan. No se deben copiar íntegramente documentos o fotografías de terceros sin revisar sus licencias y condiciones de uso; las fichas del INAH tienen condiciones de atribución y uso no comercial que deben respetarse.

## 7. Lugares, precios y estados

`data/lugares.csv` separa:

- `estado_operativo`: estado de acceso según la fuente consultada.
- `alias`: variantes de nombres frecuentes para mejorar la búsqueda del usuario.
- `precio_*_mxn`: precio por categoría de visitante cuando la fuente lo publica.
- `fuente` y `fuente_estado`: URL independiente de la tarifa/horario y del estado operativo. El agente muestra ambas cuando son distintas.
- `fecha_consulta` y `fecha_estado`: cuándo se revisó el dato.
- `verificado`: `si` cuando una fuente institucional vigente respalda el importe; `referencia` cuando hay un importe pero no se pudo confirmar que siga vigente o las fuentes difieren (se muestra con aviso, se puede usar en cálculos y la respuesta final siempre añade una nota de discrepancia, columna `precio_alternativo`); `no` significa que no se debe ofrecer un importe.

**Estado de las tarifas de entrada (consultadas el 6 de diciembre de 2026):**

| Sitio | Nacionales | Extranjeros | Residentes de Yucatán | Estado |
|---|---|---|---|---|
| Chichén Itzá | $310 | $697 | gratis | **Verificado.** Boleto Único INAH-AAFY vigente desde el 27-abr-2026: INAH $105 + cuota estatal $205 / $592 |
| Uxmal | $269 | $586 | $105 | Referencia (cifras de enero de 2026; la cuota estatal pudo actualizarse) |
| Ek Balam | $237 | $691 | $105 | Referencia (ídem) |
| Kabah | $249 | $636 | $249 | Referencia (la ficha INAH solo lista la cuota federal) |
| Dzibilchaltún | $105 | $105 | — | Ficha INAH (incluye museo de sitio) |
| Acanceh | $80 | $145 | sin dato | Ficha INAH |

Cifras anteriores de Chichén Itzá que **ya no aplican**: $653/$295 (ficha antigua de Lugares INAH y nota de El Universal) y $676/$303 (prensa de enero de 2026, antes de que la cuota estatal subiera de $571/$198 a $592/$205). Por eso quien pregunte por 3 nacionales en Chichén Itzá recibe **$930**. Los horarios también difieren entre fichas (08:00-16:00 según Lugares INAH y la administración del sitio; 08:00-17:00 con último acceso a las 16:00 según otra ficha del INAH): conviene confirmar.

El sistema no aplica automáticamente gratuidades ni descuentos (domingos, estudiantes, profesores, INAPAM, menores de 13 años) porque dependen de condiciones y de cuotas estatales que el CSV no desglosa; en esos casos el agente pide confirmar en taquilla. Para varios sitios suma con la calculadora solo cuando todos los importes y la categoría del visitante están disponibles. Mayapán, Loltún y Balamcanché siguen sin horario ni precio mientras no haya reapertura confirmada. Las tarifas pueden cambiar (la cuota estatal se actualiza cada año): confirma siempre antes de viajar.

La herramienta `Lugares` tiene una política de fallo seguro: solamente considera visitable un registro con estado `abierta_segun_inah` o `abierta_verificada`. Para `estado_por_confirmar`, `sin_verificar`, `reapertura_no_confirmada` o `temporalmente_cerrada_inah`, no publica horario ni precio. Un dato desconocido nunca se interpreta como abierto.

En la versión consultada, Mayapán tiene reapertura no confirmada; Loltún y Balamcanché aparecen temporalmente cerradas en sus fichas del INAH. Revisar las fichas oficiales antes de recomendar cualquier visita.

## 8. Cuota, errores y caché

- `429` por cuota diaria: se muestra un mensaje claro y **no se reintenta automáticamente**. Revisa https://aistudio.google.com/rate-limit. Crear otra API Key del mismo proyecto no crea cuota adicional.
- `502`, `503` y `504` temporales: se realizan hasta `RETRY_ATTEMPTS` intentos con espera progresiva.
- `401`, `403` y `404`: se convierten en mensajes de configuración o permisos; no se reintentan.
- La caché SQLite evita llamadas repetidas. Por defecto conserva preguntas generales durante 6 horas y preguntas operativas durante 15 minutos. Cambiar documentos, CSV, umbral o modelo cambia la huella de caché.
- La casilla `Forzar una respuesta nueva` omite la caché y puede consumir una nueva solicitud de Gemini.

La caché no convierte información temporal en verdad. Para una exposición o consulta de precios, comprueba la fecha de consulta de la fuente y usa `Forzar una respuesta nueva` cuando corresponda.

## 9. Configuración (`.env`)

Los valores por defecto están en `.env.example`:

- `GOOGLE_API_KEY`: clave privada de cada integrante.
- `GEMINI_MODEL`: modelo de generación.
- `EMBED_MODEL`: modelo de embeddings.
- `MIN_SCORE`: umbral inicial de similitud coseno (0.6); no representa una probabilidad de veracidad.
- `TOP_K`: fragmentos recuperados.
- `CHUNK_WORDS` / `CHUNK_OVERLAP`: configuración del chunking.
- `EMBED_PAUSE`: pausa entre lotes de embeddings.
- `RETRY_ATTEMPTS` / `RETRY_BASE_DELAY`: reintentos de fallos temporales.
- `CACHE_TTL_SECONDS` / `CACHE_DYNAMIC_TTL_SECONDS`: duración de caché.

No cambies el modelo sin repetir las pruebas de calidad. Los nombres disponibles y cuotas dependen del proyecto de Google AI.

## 10. Estructura del proyecto

```text
yucatan-guia/
├── app/                 API, RAG, caché y agente ReAct
├── ui/                  interfaz Streamlit
├── data/
│   ├── docs/             corpus Markdown
│   └── lugares.csv       tabla operativa
├── scripts/              indexación y utilidades
├── tests/                pruebas automatizadas y preguntas
├── evidencias/           capturas de prueba (Streamlit, /docs, abstención)
├── .env.example          plantilla sin secretos
├── .gitignore
├── requirements.txt
├── README.md
└── reporte.md             reporte académico con resultados reales
```

## 11. Límites conocidos

- El sistema no navega automáticamente a Internet en cada pregunta: responde con el corpus y el CSV que el equipo indexó.
- Las fuentes se revisan en una fecha determinada; un enlace puede cambiar o una tarifa puede actualizarse.
- Los datos de cenotes privados, horarios de operadores y servicios no verificados se dejan sin precio u horario en vez de inventarlos.
- `MIN_SCORE` es un filtro de similitud, no una evaluación de veracidad. Debe acompañarse de citas, pruebas de abstención y revisión humana.
- La caché puede devolver respuestas anteriores dentro de su periodo de vigencia. La interfaz muestra cuando una respuesta proviene de la caché.
- Este proyecto es una demostración académica, no un sistema oficial de reservaciones ni un servicio de emergencia.

## 12. Fuentes institucionales principales

- INAH: https://lugares.inah.gob.mx/ y https://datos.inah.gob.mx/datos-abiertos/zonas-arqueologicas
- UNESCO Patrimonio Mundial: https://whc.unesco.org/
- INEGI: https://www.inegi.org.mx/
- CONANP: https://www.conanp.gob.mx/
- CONAGUA: https://www.gob.mx/conagua
- INALI: https://www.inali.gob.mx/
- Ayuntamiento de Mérida: https://www.merida.gob.mx/
- Gobierno de Yucatán / SEFOTUR: https://www.yucatan.gob.mx/ y https://www.sefotur.yucatan.gob.mx/

**Última revisión de esta versión:** 6 de diciembre de 2026.
