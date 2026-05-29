"""
loader.py — Lee archivos PDF y CSV, los divide en fragmentos de texto.

¿Por qué dividir en fragmentos?
Porque enviarle todo un PDF de 100 páginas a Claude sería muy costoso y lento.
En cambio, buscaremos solo los 3-5 fragmentos más relevantes para cada pregunta.
"""

import io
import pandas as pd
import PyPDF2
from typing import List, Dict


def cargar_pdf(archivo_bytes: bytes, nombre: str, tamaño_chunk: int = 500) -> List[Dict]:
    """
    Lee un PDF y lo divide en fragmentos de texto.

    Args:
        archivo_bytes: El contenido del archivo en bytes (como llega desde Streamlit).
        nombre: El nombre del archivo, para saber de dónde viene cada fragmento.
        tamaño_chunk: Cuántas palabras tiene cada fragmento aproximadamente.

    Returns:
        Lista de diccionarios, cada uno con el texto y su origen.
    """
    lector = PyPDF2.PdfReader(io.BytesIO(archivo_bytes))
    texto_completo = ""

    for pagina in lector.pages:
        texto_pagina = pagina.extract_text()
        if texto_pagina:
            texto_completo += texto_pagina + "\n"

    return _dividir_en_chunks(texto_completo, nombre, tamaño_chunk)


def cargar_excel(archivo_bytes: bytes, nombre: str) -> tuple[List[Dict], pd.DataFrame]:
    """
    Lee un archivo Excel (.xlsx) y devuelve fragmentos de texto y un DataFrame.
    Funciona igual que cargar_csv: convierte la tabla a texto para el RAG
    y también devuelve el DataFrame para el dashboard.
    """
    df = pd.read_excel(io.BytesIO(archivo_bytes), engine="openpyxl")
    resumen = _csv_a_texto(df, nombre)
    chunks = _dividir_en_chunks(resumen, nombre, tamaño_chunk=400)
    return chunks, df


def cargar_csv(archivo_bytes: bytes, nombre: str) -> tuple[List[Dict], pd.DataFrame]:
    """
    Lee un CSV y devuelve dos cosas:
    1. Fragmentos de texto (para hacer preguntas en lenguaje natural).
    2. El DataFrame de pandas (para hacer gráficas).

    Args:
        archivo_bytes: El contenido del archivo en bytes.
        nombre: El nombre del archivo.

    Returns:
        Tupla de (lista de chunks, DataFrame).
    """
    df = pd.read_csv(io.BytesIO(archivo_bytes))

    # Convertimos el CSV a texto para poder hacer preguntas sobre él
    resumen = _csv_a_texto(df, nombre)
    chunks = _dividir_en_chunks(resumen, nombre, tamaño_chunk=400)

    return chunks, df


def _csv_a_texto(df: pd.DataFrame, nombre: str) -> str:
    """
    Convierte un DataFrame a texto descriptivo para que Claude lo entienda.
    Incluye las primeras 50 filas para no saturar el contexto.
    """
    lineas = [
        f"Archivo CSV: {nombre}",
        f"Columnas: {', '.join(df.columns.tolist())}",
        f"Total de filas: {len(df)}",
        "",
        "Estadísticas básicas:",
        df.describe(include="all").to_string(),
        "",
        "Primeras 50 filas de datos:",
        df.head(50).to_string(index=False),
    ]
    return "\n".join(lineas)


def _dividir_en_chunks(texto: str, origen: str, tamaño_chunk: int) -> List[Dict]:
    """
    Divide un texto largo en fragmentos más pequeños con solapamiento.

    El solapamiento (overlap) evita que una idea quede partida entre dos chunks:
    el final de un chunk se repite al inicio del siguiente.
    """
    palabras = texto.split()
    solapamiento = tamaño_chunk // 5  # 20% de solapamiento
    chunks = []
    inicio = 0

    while inicio < len(palabras):
        fin = inicio + tamaño_chunk
        fragmento = " ".join(palabras[inicio:fin])

        chunks.append({
            "texto": fragmento,
            "origen": origen,
            "indice": len(chunks),
        })

        inicio += tamaño_chunk - solapamiento

    return chunks
