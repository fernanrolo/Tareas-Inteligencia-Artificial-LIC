"""Interfaz Streamlit para Mi Tierra Yucatán; toda la lógica vive en FastAPI."""
from __future__ import annotations

import os
import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Mi Tierra Yucatán", page_icon="🌴", layout="wide")
st.title("🌴 Mi Tierra Yucatán")
st.caption("Asistente turístico de Yucatán · Agente ReAct + RAG · ChromaDB + Google AI")


def call(method: str, path: str, timeout: int = 120, **kw):
    try:
        response = httpx.request(method, f"{API}{path}", timeout=timeout, **kw)
    except httpx.TimeoutException:
        return None, (
            f"La API sigue activa, pero la consulta tardó más de {timeout} segundos y se canceló. "
            "Suele pasar cuando Google AI está lento o saturado y se aplican reintentos. "
            "Espera un momento y vuelve a intentarlo, o prueba el modo «RAG directo», que hace menos llamadas."
        )
    except httpx.ConnectError as exc:
        return None, f"No pude conectar con la API en {API}. Comprueba que uvicorn siga activo. Detalle: {exc}"
    except httpx.HTTPError as exc:
        return None, f"Falló la comunicación con la API en {API}: {exc}"
    if response.status_code >= 400:
        try:
            payload = response.json()
            detail = payload.get("detail", response.text)
            code = payload.get("code")
            if code:
                detail = f"{code}: {detail}"
        except Exception:
            detail = response.text
        return None, f"Error {response.status_code}: {detail}"
    return response.json(), None


health, health_error = call("GET", "/health", timeout=10)
with st.sidebar:
    st.subheader("Estado del sistema")
    if health_error:
        st.error(health_error)
    else:
        st.success(f"API activa · {health.get('chunks', 0)} fragmentos indexados")
        st.caption(f"Documentos Markdown/TXT: {health.get('documents', 0)}")
        st.caption(f"Respuestas guardadas en caché: {health.get('cache_entries', 0)}")
        if not health.get("api_key"):
            st.warning("Falta GOOGLE_API_KEY en el servidor (.env).")
        if not health.get("chroma"):
            st.error("ChromaDB no está disponible. Revisa los registros de la API.")
        elif health.get("chunks", 0) == 0:
            st.info("El índice está vacío. Abre Documentos e indexa data/docs.")

tab_docs, tab_ask = st.tabs(["📄 Documentos", "💬 Preguntar"])

with tab_docs:
    st.write("Sube documentos Markdown o TXT, o sincroniza el corpus local del proyecto.")
    uploaded = st.file_uploader("Documentos (.md / .txt)", type=["md", "txt"], accept_multiple_files=True)
    left, right = st.columns(2)
    if left.button("Indexar archivos subidos", disabled=not uploaded):
        files = [("files", (f.name, f.getvalue(), "text/plain; charset=utf-8")) for f in uploaded]
        with st.spinner("Generando embeddings e indexando…"):
            data, error = call("POST", "/ingest", timeout=1800, files=files)
        if error:
            st.error(error)
        else:
            st.success(f"Procesados {data['documents']} documentos y {data['chunks']} fragmentos.")
            st.info(f"Fragmentos obsoletos eliminados: {data.get('deleted', 0)}. Total: {data.get('total_chunks', 0)}.")
    if right.button("Sincronizar corpus del proyecto"):
        with st.spinner("Sincronizando data/docs con ChromaDB…"):
            data, error = call("POST", "/ingest", timeout=1800, data={"path": "data/docs"})
        if error:
            st.error(error)
        else:
            st.success(f"Sincronizados {data['documents']} documentos y {data['chunks']} fragmentos nuevos/actualizados.")
            st.info(f"Fragmentos obsoletos eliminados: {data.get('deleted', 0)}. Total en ChromaDB: {data.get('total_chunks', 0)}.")
    st.caption("Al sincronizar la carpeta data/docs, el índice elimina también fragmentos antiguos y documentos que ya no existen.")

with tab_ask:
    mode = st.radio("Modo", ["Agente (RAG + herramientas)", "RAG directo"], horizontal=True)
    question = st.text_area("Tu pregunta", height=90, placeholder="Quiero conocer Chichén Itzá y un cenote durante un viaje de tres días…")
    force_refresh = st.checkbox("Forzar una respuesta nueva (ignorar caché)", value=False, help="Úsalo cuando cambiaste la pregunta, documentos, fuentes o quieres volver a consultar a Gemini. Consume cuota de Google AI.")
    ask = st.button("Preguntar", type="primary", use_container_width=True)
    if ask:
        if not question.strip():
            st.warning("Escribe una pregunta.")
        else:
            agent_mode = mode.startswith("Agente")
            payload = {"question": question.strip(), "force_refresh": force_refresh}
            with st.spinner("Consultando la guía y preparando la respuesta…"):
                data, error = call("POST", "/agent" if agent_mode else "/query", timeout=300, json=payload)
            if error:
                st.error(error)
                if "429" in error or "cuota" in error.casefold():
                    st.caption("Un error 429 de cuota diaria no se soluciona reintentando de inmediato. Revisa la cuota del proyecto en Google AI Studio.")
            else:
                if data.get("cache_hit"):
                    st.info("Respuesta recuperada de la caché. No se hizo una nueva llamada de generación a Gemini.")
                elif force_refresh:
                    st.caption("Respuesta nueva: se ignoró la caché.")
                if data.get("incomplete"):
                    st.warning(data["answer"] + " La ejecución no produjo una respuesta final; no la uses como recomendación confirmada.")
                elif data.get("abstained"):
                    st.warning(data["answer"])
                else:
                    st.success(data["answer"])
                if data.get("steps") and agent_mode:
                    with st.expander(f"Herramientas y observaciones del agente ({len(data['steps'])})"):
                        for index, step in enumerate(data["steps"], 1):
                            label = step.get("action") or "Turno final"
                            st.markdown(f"**{index}. {label}**")
                            if step.get("thought", "").strip():
                                st.caption(step["thought"].strip())
                            if step.get("action_input"):
                                st.markdown(f"Entrada: `{step['action_input']}`")
                            if step.get("observation"):
                                st.text(step["observation"])
                            if step.get("final_answer"):
                                st.write(step["final_answer"])
                if data.get("citations"):
                    st.subheader("Fuentes recuperadas")
                    seen = set()
                    for citation in data["citations"]:
                        identity = (citation["source"], citation["id"])
                        if identity in seen:
                            continue
                        seen.add(identity)
                        with st.expander(f"[{citation['n']}] {citation['source']} · similitud {citation['score']:.3f}"):
                            st.write(citation["text"])
                            urls = citation.get("urls") or []
                            if urls:
                                st.markdown("**Fuentes documentales:**")
                                for url in urls:
                                    st.markdown(f"- [{url}]({url})")
                            else:
                                st.warning("Este fragmento no tiene URL de fuente registrada en el documento.")
