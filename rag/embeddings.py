"""
embeddings.py — Convierte texto en vectores numéricos y busca similitudes.

Un embedding es como un "código de significado" para un texto.
Dos textos que hablan de lo mismo tendrán códigos muy parecidos.

Usamos TF-IDF (Term Frequency-Inverse Document Frequency), una técnica clásica
que funciona muy bien sin necesidad de APIs externas ni GPU.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple


class MotorBusqueda:
    """
    Indexa fragmentos de texto y permite buscar los más relevantes
    para una pregunta dada.
    """

    def __init__(self):
        # TfidfVectorizer convierte texto a vectores numéricos.
        # min_df=1 significa que incluye palabras que aparecen al menos 1 vez.
        self.vectorizador = TfidfVectorizer(
            min_df=1,
            max_df=0.95,
            ngram_range=(1, 2),  # considera palabras solas Y pares de palabras
            strip_accents="unicode",
        )
        self.matriz_vectores = None
        self.chunks: List[Dict] = []

    def indexar(self, chunks: List[Dict]) -> None:
        """
        Recibe los fragmentos de texto y los convierte en vectores.
        Debe llamarse cada vez que se cargan documentos nuevos.
        """
        self.chunks = chunks
        textos = [chunk["texto"] for chunk in chunks]
        self.matriz_vectores = self.vectorizador.fit_transform(textos)

    def buscar(self, pregunta: str, top_k: int = 5) -> List[Dict]:
        """
        Busca los fragmentos más relevantes para una pregunta.

        Args:
            pregunta: La pregunta en lenguaje natural del usuario.
            top_k: Cuántos fragmentos devolver (generalmente 3-5).

        Returns:
            Lista de los fragmentos más relevantes, ordenados por relevancia.
        """
        if self.matriz_vectores is None or len(self.chunks) == 0:
            return []

        # Convertir la pregunta al mismo espacio de vectores
        vector_pregunta = self.vectorizador.transform([pregunta])

        # Calcular la similitud del coseno entre la pregunta y todos los chunks.
        # La similitud coseno mide el ángulo entre vectores: 1.0 = idénticos, 0.0 = sin relación.
        similitudes = cosine_similarity(vector_pregunta, self.matriz_vectores)[0]

        # Obtener los índices de los top_k más similares
        indices_top = np.argsort(similitudes)[::-1][:top_k]

        resultados = []
        for idx in indices_top:
            if similitudes[idx] > 0:  # ignorar fragmentos sin ninguna relación
                chunk = self.chunks[idx].copy()
                chunk["similitud"] = float(similitudes[idx])
                resultados.append(chunk)

        return resultados

    def tiene_documentos(self) -> bool:
        return len(self.chunks) > 0
