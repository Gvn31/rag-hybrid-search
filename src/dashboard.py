import os
import re

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 600

st.set_page_config(page_title="Hybrid RAG", page_icon="🔎", layout="wide")
st.title("Hybrid RAG Document Assistant")
st.caption("Ask questions over your indexed documents, inspect sources, and compare retrieval methods.")


def request_json(method, endpoint, **kwargs):
    try:
        response = requests.request(
            method,
            f"{API_URL}{endpoint}",
            timeout=TIMEOUT,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = getattr(getattr(exc, "response", None), "text", "")
        st.error(f"API request failed: {detail or exc}")
        return None


def format_answer_citations(answer, citations):
    if not isinstance(answer, str):
        return ""

    formatted = answer
    for index, citation in enumerate(citations, start=1):
        chunk_id = citation.get("chunk_id") if isinstance(citation, dict) else None
        if isinstance(chunk_id, str) and chunk_id:
            formatted = re.sub(
                rf"\[{re.escape(chunk_id)}\]",
                f"[{index}]",
                formatted,
            )
    return formatted


ask_tab, compare_tab, documents_tab = st.tabs(
    ["Ask", "Compare retrieval", "Documents"]
)

with ask_tab:
    with st.popover("＋"):
        st.caption("Add a document to this knowledge base")
        uploaded = st.file_uploader(
            "Choose a document",
            type=["pdf", "txt", "docx", "html", "md", "pptx"],
            key="ask_upload_file",
        )
        if uploaded and st.button("Upload and index", type="primary", key="ask_upload_button"):
            with st.spinner("Saving, extracting, chunking, embedding, and indexing..."):
                upload_result = request_json(
                    "POST",
                    "/v1/ingest",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                )
            if upload_result:
                st.success(f"Indexed {upload_result['filename']}")
                st.json(upload_result.get("result", {}))

    question = st.text_area("Question", height=100, key="ask_question")
    if st.button("Ask", type="primary", key="ask_button", disabled=not question.strip()):
        with st.spinner("Searching documents and generating a cited answer..."):
            answer_result = request_json("POST", "/v1/ask", json={"query": question})
        if answer_result:
            st.session_state.pop("selected_citation_chunk_id", None)
            st.session_state["last_ask_result"] = answer_result

    # Keep the last response in session state so citation clicks do not erase it.
    result = st.session_state.get("last_ask_result")
    if result:
        supported = result.get("is_supported") is True
        if supported:
            st.markdown(
                format_answer_citations(
                    result.get("answer", ""),
                    result.get("citations", []),
                )
            )
        else:
            st.info(
                "I don't know. The supplied documents don't provide enough "
                "evidence to answer this reliably."
            )
        confidence = result.get("confidence_score")
        if confidence is not None:
            st.metric("Confidence", f"{float(confidence):.1%}")
        confidence_components = result.get("confidence_components") or {}
        if confidence_components:
            st.subheader("Confidence breakdown")
            component_labels = (
                ("Retrieval relevance", "retrieval_relevance"),
                ("Citation coverage", "citation_coverage"),
                ("Answer completeness", "answer_completeness"),
                ("Composite confidence", "composite"),
            )
            component_columns = st.columns(len(component_labels))
            for column, (label, key) in zip(component_columns, component_labels):
                value = confidence_components.get(key)
                display_value = (
                    f"{value:.1%}"
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and 0 <= value <= 1
                    else "N/A"
                )
                column.metric(label, display_value)
        st.caption(
            f"Citation accuracy: {result.get('citation_accuracy', 'N/A')} · "
            f"Answer completeness: {result.get('answer_completeness', 'N/A')} · "
            f"Supported: {result.get('is_supported', 'N/A')}"
        )
        sources = result.get("sources", [])
        citations = result.get("citations", [])
        if citations:
            st.subheader("Citations")
            citation_cols = st.columns(min(4, len(citations)))
            for index, citation in enumerate(citations):
                source = citation.get("source") or "Source"
                chunk_id = citation.get("chunk_id", "")
                if citation_cols[index % len(citation_cols)].button(
                    f"[{index + 1}] {source}",
                    key=f"citation-{index}-{chunk_id}",
                ):
                    st.session_state["selected_citation_chunk_id"] = chunk_id
        selected_id = st.session_state.get("selected_citation_chunk_id")
        selected_source = next(
            (item for item in sources if item.get("chunk_id") == selected_id),
            None,
        )
        if selected_source:
            source_metadata = selected_source.get("metadata") or {}
            source_name = source_metadata.get("source", "Source")
            source_page = source_metadata.get("page_number") or source_metadata.get("slide_number")
            page_label = f" · page/slide {source_page}" if source_page else ""
            st.success(f"Selected citation: {source_name}{page_label}")
            st.write(selected_source.get("text") or "Source text unavailable.")
        if sources:
            st.subheader("Retrieved source chunks")
            for index, source in enumerate(sources, start=1):
                metadata = source.get("metadata") or {}
                title = metadata.get("source", "Source")
                page = metadata.get("page_number") or metadata.get("slide_number")
                suffix = f" · page/slide {page}" if page else ""
                with st.expander(f"[{index}] {title}{suffix}"):
                    st.write(source.get("text") or "Text unavailable in the BM25 index.")
                    st.caption(f"Chunk: {source.get('chunk_id', 'unknown')}")

with compare_tab:
    comparison_question = st.text_area("Question to compare", height=100, key="compare_question")
    if st.button(
        "Compare hybrid and dense search",
        key="compare_button",
        disabled=not comparison_question.strip(),
    ):
        with st.spinner("Running both retrieval methods..."):
            result = request_json(
                "POST",
                "/v1/compare",
                json={"query": comparison_question},
            )
        if result:
            hybrid_col, dense_col = st.columns(2)
            for column, label, chunks in (
                (hybrid_col, "Hybrid search", result.get("hybrid", [])),
                (dense_col, "Dense-only search", result.get("dense_only", [])),
            ):
                with column:
                    st.subheader(label)
                    if not chunks:
                        st.info("No chunks retrieved.")
                    for index, chunk in enumerate(chunks, start=1):
                        metadata = chunk.get("metadata") or {}
                        with st.expander(
                            f"{index}. {metadata.get('source', 'Source')} · "
                            f"{chunk.get('id', '')}"
                        ):
                            st.write(chunk.get("text", ""))
                            st.caption(f"Retrieval score: {chunk.get('score')}")

with documents_tab:
    if st.button("Refresh document list"):
        result = request_json("GET", "/v1/documents")
        if result:
            st.write(f"Indexed documents: {result.get('document_count', 0)}")
            st.dataframe(result.get("documents", []), use_container_width=True)
    else:
        st.caption("Select Refresh document list to view indexed sources and chunk counts.")
