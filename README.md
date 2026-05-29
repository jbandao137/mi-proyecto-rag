# Asistente RAG con Groq

Un asistente de inteligencia artificial que te permite hacer preguntas en lenguaje natural sobre tus propios documentos PDF y CSV, potenciado por la API **gratuita** de Groq (modelo `llama-3.1-8b-instant`).

## Captura de pantalla

![Interfaz del asistente RAG](screenshots/demo.png)

> _Captura pendiente — próximamente se añadirá una imagen de la app en funcionamiento._

## ¿Qué es RAG?

**RAG** (Retrieval-Augmented Generation) es una técnica que permite a una IA responder preguntas sobre documentos específicos que tú le proporcionas. En lugar de inventar respuestas, el sistema:

1. **Busca** los fragmentos más relevantes dentro de tus archivos.
2. **Entrega** ese contexto a Groq junto con tu pregunta.
3. **Genera** una respuesta fundamentada en tu información real.

## Características

- 📄 **Soporte para PDF**: extrae y analiza texto de documentos PDF.
- 📊 **Soporte para CSV**: analiza datos tabulares y genera gráficas automáticas.
- 💬 **Chat conversacional**: mantiene el historial de la conversación.
- 📈 **Dashboard de datos**: histogramas, mapas de calor y gráficas de barras para CSVs.
- 🔍 **Transparencia**: muestra los fragmentos usados como contexto en cada respuesta.
- 🔒 **Seguro**: la API key nunca se escribe en el código, se lee desde variables de entorno.
- 🆓 **Gratuito**: usa `llama-3.1-8b-instant`, disponible en el nivel gratuito de Groq Cloud.

## Requisitos previos

- Python 3.10 o superior
- Una API key de Groq Cloud (gratuita, no requiere tarjeta de crédito)

## Cómo obtener tu API key gratuita

1. Ve a [https://console.groq.com/keys](https://console.groq.com/keys)
2. Crea una cuenta gratuita (puedes usar Google o GitHub).
3. Haz clic en **"Create API key"**.
4. Copia la clave generada (empieza con `gsk_...`).

## Instalación paso a paso

### 1. Clonar o descargar el proyecto

```bash
git clone <url-del-repositorio>
cd mi-proyecto-rag
```

### 2. Crear un entorno virtual (muy recomendado)

Un entorno virtual aísla las librerías de este proyecto de las del resto de tu sistema.

```bash
# Crear el entorno
python -m venv venv

# Activarlo (Linux/Mac)
source venv/bin/activate

# Activarlo (Windows)
venv\Scripts\activate
```

Sabrás que está activo porque verás `(venv)` al inicio de tu terminal.

### 3. Instalar las dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar la API key

Copia el archivo de ejemplo y añade tu clave real:

```bash
cp .env.example .env
```

Abre el archivo `.env` con cualquier editor de texto y reemplaza el valor:

```
GROQ_API_KEY=gsk_tu-clave-real-aqui
```

> ⚠️ **Importante:** Nunca compartas el archivo `.env` ni lo subas a GitHub. Ya está incluido en `.gitignore` para protegerlo.

### 5. Ejecutar la aplicación

```bash
streamlit run app.py
```

Se abrirá automáticamente en tu navegador en `http://localhost:8501`.

## Cómo usar la aplicación

### Subir documentos

1. En el panel lateral izquierdo, haz clic en **"Browse files"**.
2. Selecciona uno o más archivos PDF o CSV.
3. Haz clic en **"⚙️ Procesar archivos"** y espera a que termine.

### Hacer preguntas (pestaña Chat)

Una vez procesados los archivos, escribe tu pregunta en el campo de texto inferior. Ejemplos:

- *"¿Cuál es el tema principal del documento?"*
- *"¿Qué dice el PDF sobre los resultados del tercer trimestre?"*
- *"¿Cuál es el promedio de ventas en el CSV?"*
- *"¿Qué columnas tiene el archivo de datos?"*

### Ver gráficas (pestaña Dashboard)

Si subiste archivos CSV, la pestaña **Dashboard de datos** mostrará:

- Vista previa de los datos y estadísticas descriptivas.
- **Histogramas** de distribución para columnas numéricas.
- **Mapa de calor** de correlaciones entre variables.
- **Gráfica de barras** comparando categorías con valores numéricos.

## Estructura del proyecto

```
mi-proyecto-rag/
├── app.py              ← Interfaz web con Streamlit
├── requirements.txt    ← Dependencias del proyecto
├── .env.example        ← Plantilla para la API key
├── .env                ← Tu API key (NO subir a git)
├── .gitignore          ← Archivos a ignorar en git
├── README.md           ← Este archivo
└── rag/
    ├── __init__.py     ← Marca la carpeta como módulo Python
    ├── loader.py       ← Lee PDFs y CSVs, divide en fragmentos
    ├── embeddings.py   ← Vectoriza texto y busca por similitud
    └── assistant.py    ← Se comunica con la API de Groq
```

## Cómo funciona internamente

```
Usuario sube PDF/CSV
        ↓
  loader.py divide el texto en fragmentos pequeños (chunks)
        ↓
  embeddings.py convierte cada chunk en un vector numérico (TF-IDF)
        ↓
  Usuario escribe una pregunta
        ↓
  embeddings.py busca los 5 chunks más similares a la pregunta
        ↓
  assistant.py envía a Groq: [contexto relevante + pregunta]
        ↓
  Groq responde basándose únicamente en el contexto dado
```

## Solución de problemas frecuentes

| Error | Solución |
|-------|----------|
| `No se encontró GROQ_API_KEY` | Asegúrate de haber creado el archivo `.env` con tu clave |
| `ModuleNotFoundError` | Ejecuta `pip install -r requirements.txt` con el entorno virtual activo |
| `Invalid API Key` | Verifica que copiaste bien la clave desde console.groq.com |
| El PDF no extrae texto | Algunos PDFs están escaneados como imágenes; necesitarían OCR (no incluido) |
| Respuestas poco relevantes | Intenta ser más específico en tu pregunta |

## Tecnologías utilizadas

| Librería | Uso |
|----------|-----|
| [Groq SDK](https://console.groq.com/docs/openai) | Comunicación con Groq / LLaMA |
| [Streamlit](https://streamlit.io/) | Interfaz web |
| [PyPDF2](https://pypdf2.readthedocs.io/) | Lectura de PDFs |
| [pandas](https://pandas.pydata.org/) | Análisis de datos CSV |
| [scikit-learn](https://scikit-learn.org/) | Vectorización TF-IDF y búsqueda por similitud |
| [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) | Gráficas |

## Qué aprendí construyendo esto

Este fue mi primer proyecto real de inteligencia artificial y aprendí un montón de cosas que no esperaba:

- **RAG no es magia, es lógica.** Al principio pensé que la IA "entendía" los documentos de alguna forma misteriosa. En realidad es más parecido a un buscador muy inteligente: divide el texto en pedazos, los compara con tu pregunta y le pasa al modelo solo lo más relevante. Eso me pareció genial.

- **Los entornos virtuales sí importan.** La primera vez que intenté instalar librerías sin `venv` rompí algo en mi sistema. Ahora entiendo por qué existe esa buena práctica.

- **Las APIs key son como contraseñas.** Aprendí que nunca debo escribirlas directamente en el código. Usar `.env` y `.gitignore` es la forma correcta de protegerlas.

- **Streamlit hace milagros.** Antes pensaba que hacer una interfaz web requería saber HTML, CSS y JavaScript. Con Streamlit pude tener una app visual en minutos escribiendo solo Python.

- **TF-IDF es más interesante de lo que parece.** Es una forma matemática de medir qué tan "importante" es una palabra en un texto. Sin saberlo, estaba aplicando conceptos de lingüística computacional desde mi primer proyecto.

Este proyecto me dio confianza para seguir aprendiendo. Si eres principiante como yo cuando empecé, espero que el código comentado te sirva de referencia.

## Licencia

MIT License — libre para usar, modificar y distribuir.
