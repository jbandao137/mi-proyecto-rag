"""
assistant.py — Se comunica con la API de Groq usando el contexto recuperado.

El flujo es:
1. Recibe la pregunta del usuario y los fragmentos relevantes.
2. Construye un prompt que le dice a Groq: "usa SOLO esta información para responder".
3. Devuelve la respuesta del modelo.

La API de Groq es compatible con el formato OpenAI: roles "system", "user", "assistant"
y el método client.chat.completions.create().
"""

import os
from groq import Groq
from typing import List, Dict

MODELO = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """Eres un asistente experto en análisis de documentos.
Tu trabajo es responder preguntas basándote ÚNICAMENTE en los fragmentos de contexto proporcionados.

Reglas importantes:
- Si la respuesta está en el contexto, respóndela de forma clara y precisa.
- Si el contexto no tiene suficiente información, dilo honestamente: "No encontré esa información en los documentos cargados."
- Nunca inventes datos que no estén en el contexto.
- Responde en español, de forma amigable y estructurada.
- Si hay números o estadísticas relevantes, inclúyelos en tu respuesta."""


def _obtener_cliente() -> Groq:
    """
    Crea y devuelve un cliente de Groq leyendo la API key desde la variable de entorno.
    Lanza un error claro si la clave no está configurada.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "No se encontró GROQ_API_KEY. "
            "Crea un archivo .env con tu clave (ver .env.example). "
            "Puedes obtenerla gratis en https://console.groq.com/keys"
        )
    return Groq(api_key=api_key)


def generar_resumen(chunks: List[Dict]) -> str:
    """
    Genera un resumen ejecutivo del documento a partir de sus primeros fragmentos.
    Útil para darle al usuario una visión rápida del contenido al subir un archivo.
    """
    cliente = _obtener_cliente()

    texto_muestra = "\n\n".join(
        f"[Fragmento {i + 1}]\n{chunk['texto']}"
        for i, chunk in enumerate(chunks[:10])
    )

    mensajes = [
        {
            "role": "system",
            "content": (
                "Eres un experto en síntesis de documentos. "
                "Genera resúmenes concisos, claros y bien estructurados en español."
            ),
        },
        {
            "role": "user",
            "content": (
                "Analiza los siguientes fragmentos de un documento y genera:\n"
                "1. Un resumen ejecutivo de 2-3 párrafos que capture los puntos principales.\n"
                "2. Una lista con los temas clave que cubre el documento.\n\n"
                f"Fragmentos del documento:\n\n{texto_muestra}"
            ),
        },
    ]

    resp = cliente.chat.completions.create(
        model=MODELO,
        messages=mensajes,
        max_tokens=800,
    )
    return resp.choices[0].message.content


def sugerir_preguntas(chunks: List[Dict]) -> List[str]:
    """
    Devuelve 3 preguntas relevantes que el usuario podría hacer sobre el documento.
    Se llama justo después de procesar un archivo para guiar al usuario.
    """
    cliente = _obtener_cliente()

    texto_muestra = "\n\n".join(
        f"[Fragmento {i + 1}]\n{chunk['texto']}"
        for i, chunk in enumerate(chunks[:8])
    )

    mensajes = [
        {
            "role": "system",
            "content": (
                "Eres un asistente que ayuda a los usuarios a explorar documentos "
                "con preguntas inteligentes y relevantes. Responde siempre en español."
            ),
        },
        {
            "role": "user",
            "content": (
                "Basándote en el siguiente contenido de un documento, sugiere exactamente "
                "3 preguntas que un usuario podría hacer para entender mejor el documento.\n\n"
                "Requisitos:\n"
                "- Las preguntas deben ser específicas al contenido del documento.\n"
                "- Deben ser útiles y directas.\n"
                "- Responde ÚNICAMENTE con las 3 preguntas, una por línea, sin numeración ni formato extra.\n\n"
                f"Contenido del documento:\n\n{texto_muestra}"
            ),
        },
    ]

    resp = cliente.chat.completions.create(
        model=MODELO,
        messages=mensajes,
        max_tokens=300,
    )
    texto = resp.choices[0].message.content.strip()
    return [p.strip() for p in texto.split("\n") if p.strip()][:3]


def responder(
    pregunta: str,
    chunks_relevantes: List[Dict],
    historial: List[Dict] = None,
) -> str:
    """
    Envía la pregunta a Groq junto con el contexto recuperado del RAG.

    Args:
        pregunta: La pregunta del usuario.
        chunks_relevantes: Los fragmentos de texto más relevantes encontrados.
        historial: Mensajes anteriores de la conversación (para memoria).

    Returns:
        La respuesta del modelo como texto.
    """
    cliente = _obtener_cliente()

    # Construir el bloque de contexto a partir de los fragmentos
    if chunks_relevantes:
        partes_contexto = []
        for i, chunk in enumerate(chunks_relevantes, 1):
            partes_contexto.append(
                f"[Fragmento {i} — Origen: {chunk['origen']}]\n{chunk['texto']}"
            )
        contexto = "\n\n---\n\n".join(partes_contexto)
    else:
        contexto = "No se encontraron documentos relevantes."

    # El mensaje actual incluye el contexto + la pregunta
    mensaje_usuario = f"""Contexto de los documentos:

{contexto}

---

Pregunta: {pregunta}"""

    # Construir la lista de mensajes: system + historial previo + mensaje actual
    mensajes = [{"role": "system", "content": SYSTEM_PROMPT}]
    if historial:
        mensajes.extend(historial)
    mensajes.append({"role": "user", "content": mensaje_usuario})

    respuesta = cliente.chat.completions.create(
        model=MODELO,
        messages=mensajes,
    )
    return respuesta.choices[0].message.content
