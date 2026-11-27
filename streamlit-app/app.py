"""Streamlit chat for Factorio Wiki."""

from __future__ import annotations

import logging
from threading import Lock
from urllib.parse import urlsplit

import streamlit as st

from src.config import load_settings
from src.contracts import ProjectError
from src.database.retriever import create_retriever
from src.rag.generation import create_llm
from src.rag.service import answer


_LOGGER = logging.getLogger(__name__)
_DEFAULT_ERROR = "Could not generate an answer. Please try again."
_ERROR_MESSAGES = {
    "INVALID_INPUT": "Please check your question and try again.",
    "CONFIGURATION": "The application is not configured correctly.",
    "DATABASE_NOT_READY": "The search index is not ready yet.",
    "RETRIEVAL_ERROR": "Search is temporarily unavailable. Please try again.",
    "LLM_TIMEOUT": "The model took too long to respond. Please try again.",
    "LLM_ERROR": "The language model is unavailable. Please try again.",
    "LLM_RESPONSE": "The model returned an invalid response. Please try again.",
}


@st.cache_resource(show_spinner=False)
def load_resources():
    settings = load_settings()
    llm = create_llm(settings)
    retriever = create_retriever(settings)
    return settings, retriever, llm, Lock()


def ask(question, conversation):
    """Send a question and recent successful turns to the RAG chain."""
    turn = {"question": question}
    if not question:
        return {**turn, "error": "Please enter a question."}

    try:
        settings, retriever, llm, search_lock = load_resources()
        max_chars = settings["MAX_QUESTION_CHARS"]
        if len(question) > max_chars:
            message = f"Question is too long. Maximum: {max_chars} characters."
            return {**turn, "error": message}

        successful_turns = [item for item in conversation if "answer" in item]
        history = successful_turns[-settings["HISTORY_TURNS"]:]

        # The cached local Qdrant client is shared across Streamlit sessions.
        with search_lock:
            result = answer(question, history, retriever, llm, settings)
    except ProjectError as exc:
        return {**turn, "error": _ERROR_MESSAGES.get(exc.code, _DEFAULT_ERROR)}
    except Exception as exc:
        _LOGGER.error("Could not process the question: %s", type(exc).__name__)
        return {**turn, "error": _DEFAULT_ERROR}

    if result["status"] == "error":
        error = result["error"]
        return {**turn, "error": _ERROR_MESSAGES.get(error["code"], _DEFAULT_ERROR)}
    return {**turn, "answer": result["answer"], "sources": result["sources"]}


def show_question(question):
    with st.chat_message("user"):
        st.text(question)


def show_reply(turn):
    if "error" in turn:
        st.error(turn["error"])
        return

    st.markdown(turn["answer"])
    if not turn["sources"]:
        return

    with st.expander("Sources", expanded=True):
        for source in turn["sources"]:
            title = source["title"] or "Untitled source"
            label = f'[{source["source_id"]}] {title}'
            if source["section"]:
                label += f' — {source["section"]}'

            url = source["url"]
            try:
                parsed_url = urlsplit(url)
                web_link = parsed_url.scheme in {"http", "https"} and parsed_url.netloc
            except ValueError:
                web_link = False

            if web_link:
                st.link_button(label, url)
            else:
                st.text(label)


def main():
    st.set_page_config(page_title="Factorio Wiki")
    st.title("Factorio Wiki")

    conversation = st.session_state.setdefault("conversation", [])
    for turn in conversation:
        show_question(turn["question"])
        with st.chat_message("assistant"):
            show_reply(turn)

    question = st.chat_input("Ask a question")
    if question is not None:
        question = question.strip()
        show_question(question)
        with st.chat_message("assistant"):
            with st.spinner("Generating an answer…"):
                turn = ask(question, conversation)
            show_reply(turn)
        conversation.append(turn)


if __name__ == "__main__":
    main()
