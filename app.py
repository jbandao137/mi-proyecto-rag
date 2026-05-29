"""
app.py — Interfaz principal del asistente RAG.

Ejecutar con: streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

from rag.loader import cargar_pdf, cargar_csv, cargar_excel
from rag.embeddings import MotorBusqueda
from rag.assistant import responder, generar_resumen, sugerir_preguntas

load_dotenv()

# ── Configuración de la página ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Asistente RAG",
    page_icon="🤖",
    layout="wide",
)

# ── CSS personalizado ──────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Encabezado principal con gradiente */
.hero-header {
    background: linear-gradient(135deg, #1a1a3e 0%, #2d1b69 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.5rem;
    border: 1px solid #3d2b79;
}
.hero-header h1 { margin: 0; color: white; font-size: 2rem; }
.hero-header p  { margin: 0.4rem 0 0; color: #a78bfa; font-size: 1.05rem; }

/* Tarjeta de resumen por archivo */
.doc-card {
    background: #16213e;
    border-left: 4px solid #7c3aed;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
}

/* Etiqueta de tipo de archivo */
.badge {
    display: inline-block;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-weight: bold;
    margin-left: 6px;
}
.badge-pdf   { background: #7f1d1d; color: #fca5a5; }
.badge-csv   { background: #14532d; color: #86efac; }
.badge-xlsx  { background: #14532d; color: #6ee7b7; }

/* Fila de estadísticas de archivo tabular */
.stats-row {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin: 0.5rem 0;
}
.stat-chip {
    background: #1e3a5f;
    border: 1px solid #2d5987;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.82rem;
    color: #93c5fd;
    white-space: nowrap;
}
</style>
""", unsafe_allow_html=True)

# ── Estado de sesión ───────────────────────────────────────────────────────────
defaults = {
    "motor": MotorBusqueda(),
    "historial_chat": [],
    "dataframes": {},
    "chunks_cargados": [],
    "nombres_docs": [],
    "resumen_actual": "",
    "preguntas_sugeridas": [],
    "pregunta_seleccionada": None,
}
for clave, valor in defaults.items():
    if clave not in st.session_state:
        st.session_state[clave] = valor


# ── Encabezado ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>🤖 Asistente RAG</h1>
    <p>Analiza documentos con inteligencia artificial &nbsp;·&nbsp; PDF &nbsp;·&nbsp; CSV &nbsp;·&nbsp; Excel</p>
</div>
""", unsafe_allow_html=True)

# Métricas globales (solo cuando hay documentos cargados)
if st.session_state.motor.tiene_documentos():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Documentos", len(st.session_state.nombres_docs))
    c2.metric("🧩 Fragmentos indexados", len(st.session_state.chunks_cargados))
    c3.metric("📊 Archivos tabulares", len(st.session_state.dataframes))
    c4.metric("💬 Preguntas realizadas", len(st.session_state.historial_chat) // 2)
    st.divider()


# ── Barra lateral ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Cargar documentos")

    archivos = st.file_uploader(
        "Sube uno o más archivos",
        type=["pdf", "csv", "xlsx"],
        accept_multiple_files=True,
        help="Formatos soportados: PDF, CSV y Excel (.xlsx)",
    )

    if archivos:
        if st.button("⚙️ Procesar archivos", type="primary", use_container_width=True):
            nuevos_chunks = []
            progreso = st.progress(0)

            for i, archivo in enumerate(archivos):
                nombre = archivo.name
                bytes_archivo = archivo.read()

                with st.spinner(f"Procesando {nombre}…"):
                    if nombre.endswith(".pdf"):
                        chunks = cargar_pdf(bytes_archivo, nombre)
                        nuevos_chunks.extend(chunks)

                    elif nombre.endswith(".csv"):
                        chunks, df = cargar_csv(bytes_archivo, nombre)
                        nuevos_chunks.extend(chunks)
                        st.session_state.dataframes[nombre] = df

                    elif nombre.endswith(".xlsx"):
                        chunks, df = cargar_excel(bytes_archivo, nombre)
                        nuevos_chunks.extend(chunks)
                        st.session_state.dataframes[nombre] = df

                    if nombre not in st.session_state.nombres_docs:
                        st.session_state.nombres_docs.append(nombre)

                progreso.progress((i + 1) / len(archivos))

            st.session_state.chunks_cargados.extend(nuevos_chunks)
            st.session_state.motor.indexar(st.session_state.chunks_cargados)

            # Generar resumen y preguntas sugeridas con los nuevos chunks
            with st.spinner("🧠 Generando resumen y preguntas sugeridas…"):
                try:
                    muestra = nuevos_chunks[:15]
                    st.session_state.resumen_actual = generar_resumen(muestra)
                    st.session_state.preguntas_sugeridas = sugerir_preguntas(muestra)
                except Exception as e:
                    st.warning(f"No se pudo generar el resumen automático: {e}")

            st.success(
                f"✅ {len(archivos)} archivo(s) procesados · "
                f"{len(nuevos_chunks)} fragmentos indexados"
            )

    # Lista de documentos cargados
    if st.session_state.nombres_docs:
        st.divider()
        st.markdown("## 📚 Documentos cargados")
        for nombre in st.session_state.nombres_docs:
            if nombre.endswith(".pdf"):
                icono, clase = "📄", "badge-pdf"
                tipo = "PDF"
            elif nombre.endswith(".csv"):
                icono, clase = "📊", "badge-csv"
                tipo = "CSV"
            else:
                icono, clase = "📗", "badge-xlsx"
                tipo = "Excel"
            st.markdown(
                f'<div class="doc-card">{icono} {nombre}'
                f' <span class="badge {clase}">{tipo}</span></div>',
                unsafe_allow_html=True,
            )

    # Estadísticas rápidas de archivos tabulares
    if st.session_state.dataframes:
        st.divider()
        st.markdown("## 📈 Stats rápidas")
        for nombre, df in st.session_state.dataframes.items():
            with st.expander(f"📊 {nombre}"):
                col_a, col_b = st.columns(2)
                col_a.metric("Filas", f"{len(df):,}")
                col_b.metric("Columnas", len(df.columns))

                nums = df.select_dtypes(include="number")
                if not nums.empty:
                    col_c, col_d = st.columns(2)
                    col_c.metric("Nulos", int(df.isnull().sum().sum()))
                    col_d.metric("Cols numéricas", len(nums.columns))
                    stats = nums.agg(["mean", "min", "max"]).T.round(2)
                    stats.columns = ["Media", "Mín", "Máx"]
                    st.dataframe(stats, use_container_width=True)

    # Botón limpiar
    if st.session_state.chunks_cargados:
        st.divider()
        if st.button("🗑️ Limpiar todo", use_container_width=True,
                     help="Elimina todos los documentos y el historial de chat"):
            for clave, valor in defaults.items():
                # Reiniciar con valores por defecto (motor nuevo, listas vacías, etc.)
                st.session_state[clave] = valor if not callable(valor) else valor()
            st.session_state.motor = MotorBusqueda()
            st.rerun()


# ── Pestañas principales ───────────────────────────────────────────────────────
tab_chat, tab_resumen, tab_dashboard = st.tabs([
    "💬 Chat",
    "📝 Resumen del documento",
    "📊 Dashboard de datos",
])


# ══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1: Chat
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    if not st.session_state.motor.tiene_documentos():
        st.info("👈 Sube archivos en el panel lateral y haz clic en **Procesar archivos** para comenzar.")
    else:
        # Preguntas sugeridas como botones clicables
        if st.session_state.preguntas_sugeridas:
            st.markdown("**💡 Preguntas sugeridas sobre tus documentos:**")
            cols_sug = st.columns(len(st.session_state.preguntas_sugeridas))
            for idx, (col_s, preg_s) in enumerate(
                zip(cols_sug, st.session_state.preguntas_sugeridas)
            ):
                with col_s:
                    if st.button(preg_s, key=f"sug_{idx}", use_container_width=True):
                        st.session_state.pregunta_seleccionada = preg_s
            st.divider()

        # Historial de conversación
        for mensaje in st.session_state.historial_chat:
            with st.chat_message(mensaje["role"]):
                st.markdown(mensaje["content"])

        # Leer pregunta sugerida seleccionada (si la hay) y limpiar el estado
        pregunta_inicial = st.session_state.pregunta_seleccionada
        st.session_state.pregunta_seleccionada = None

        pregunta = st.chat_input("Escribe tu pregunta aquí…")
        pregunta = pregunta or pregunta_inicial

        if pregunta:
            with st.chat_message("user"):
                st.markdown(pregunta)

            with st.spinner("🔍 Buscando en los documentos…"):
                chunks_relevantes = st.session_state.motor.buscar(pregunta, top_k=5)

            with st.spinner("🤖 El asistente está pensando…"):
                try:
                    historial_reciente = st.session_state.historial_chat[-6:]
                    respuesta = responder(pregunta, chunks_relevantes, historial_reciente)
                except ValueError as e:
                    respuesta = f"❌ Error de configuración: {e}"
                except Exception as e:
                    respuesta = f"❌ Error al contactar con el modelo: {e}"

            with st.chat_message("assistant"):
                st.markdown(respuesta)

            st.session_state.historial_chat.append({"role": "user", "content": pregunta})
            st.session_state.historial_chat.append({"role": "assistant", "content": respuesta})

            if chunks_relevantes:
                with st.expander("🔍 Ver fragmentos usados como contexto"):
                    for chunk in chunks_relevantes:
                        st.markdown(
                            f"**Origen:** `{chunk['origen']}` | "
                            f"Relevancia: `{chunk['similitud']:.2f}`"
                        )
                        st.text(
                            chunk["texto"][:300] + "…"
                            if len(chunk["texto"]) > 300
                            else chunk["texto"]
                        )
                        st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2: Resumen del documento
# ══════════════════════════════════════════════════════════════════════════════
with tab_resumen:
    if not st.session_state.resumen_actual:
        st.info("👈 Sube y procesa archivos para ver el resumen generado automáticamente por IA.")
    else:
        st.subheader("📝 Resumen automático generado por IA")
        st.markdown(st.session_state.resumen_actual)

        if st.session_state.preguntas_sugeridas:
            st.divider()
            st.subheader("💡 Preguntas que podrías hacer")
            for i, q in enumerate(st.session_state.preguntas_sugeridas, 1):
                st.markdown(f"**{i}.** {q}")
            st.caption("Puedes escribir estas preguntas directamente en la pestaña 💬 Chat.")


# ══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 3: Dashboard de datos
# ══════════════════════════════════════════════════════════════════════════════
with tab_dashboard:
    if not st.session_state.dataframes:
        st.info("👈 Sube uno o más archivos CSV o Excel para ver el dashboard.")
    else:
        nombre_tabla = st.selectbox(
            "Selecciona el archivo a visualizar:",
            options=list(st.session_state.dataframes.keys()),
        )

        df = st.session_state.dataframes[nombre_tabla]
        columnas_numericas = df.select_dtypes(include=["number"]).columns.tolist()
        columnas_texto = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Métricas destacadas
        st.subheader("🔎 Resumen del archivo")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📋 Filas", f"{len(df):,}")
        col2.metric("📐 Columnas", len(df.columns))
        col3.metric("🔢 Cols numéricas", len(columnas_numericas))
        col4.metric("⚠️ Valores nulos", int(df.isnull().sum().sum()))

        st.dataframe(df.head(20), use_container_width=True)

        # Estadísticas descriptivas automáticas
        if columnas_numericas:
            st.subheader("📈 Estadísticas descriptivas automáticas")
            stats_df = df[columnas_numericas].agg(["mean", "min", "max", "std"]).T.round(3)
            stats_df.columns = ["Media", "Mínimo", "Máximo", "Desv. Est."]
            stats_df.insert(0, "Nulos", df[columnas_numericas].isnull().sum().values)
            st.dataframe(stats_df, use_container_width=True)

        with st.expander("📋 Ver estadísticas completas (describe)"):
            st.dataframe(df.describe(include="all"), use_container_width=True)

        # Gráficas
        st.subheader("📊 Visualizaciones")

        if not columnas_numericas:
            st.warning("No se encontraron columnas numéricas para graficar.")
        else:
            st.markdown("#### Distribución de columnas numéricas")
            col_sel = st.multiselect(
                "Selecciona columnas para el histograma:",
                options=columnas_numericas,
                default=columnas_numericas[:3],
            )

            if col_sel:
                n_cols = min(len(col_sel), 3)
                n_rows = (len(col_sel) + n_cols - 1) // n_cols
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
                axes = [axes] if len(col_sel) == 1 else axes.flatten()

                for i, col in enumerate(col_sel):
                    sns.histplot(df[col].dropna(), ax=axes[i], kde=True, color="#7c3aed")
                    axes[i].set_title(col)
                    axes[i].set_xlabel("")

                for j in range(len(col_sel), len(axes)):
                    axes[j].set_visible(False)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            if len(columnas_numericas) >= 2:
                st.markdown("#### Mapa de calor de correlaciones")
                fig2, ax2 = plt.subplots(figsize=(8, 6))
                sns.heatmap(
                    df[columnas_numericas].corr(),
                    annot=True, fmt=".2f", cmap="coolwarm",
                    ax=ax2, linewidths=0.5,
                )
                ax2.set_title("Correlación entre variables numéricas")
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

            if columnas_texto:
                st.markdown("#### Comparación por categoría")
                col_cat = st.selectbox("Columna categórica (eje X):", columnas_texto)
                col_num = st.selectbox("Columna numérica (eje Y):", columnas_numericas)

                top_n = 15
                conteo = df.groupby(col_cat)[col_num].mean().nlargest(top_n)

                fig3, ax3 = plt.subplots(figsize=(10, 5))
                sns.barplot(x=conteo.index, y=conteo.values, palette="viridis", ax=ax3)
                ax3.set_title(f"Promedio de '{col_num}' por '{col_cat}' (top {top_n})")
                ax3.set_xlabel(col_cat)
                ax3.set_ylabel(f"Promedio de {col_num}")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                st.pyplot(fig3)
                plt.close(fig3)
