"""Streamlit UI.  Run: streamlit run app.py"""
import streamlit as st

import config
import traceback
import history_store
from ingest import ingest
from openai import OpenAI
import httpx
import config


st.set_page_config(page_title="Employee Knowledge Assistant", page_icon="💬")
st.title("💬 Employee Knowledge Assistant")


@st.cache_resource(show_spinner="Loading models...")
def get_assistant():
    from assistant import EmployeeAssistant
    return EmployeeAssistant()



if "messages" not in st.session_state:
    st.session_state.messages = []
if "conv_id" not in st.session_state:
    st.session_state.conv_id = history_store.new_id()


def _new_chat():
    st.session_state.messages = []
    st.session_state.conv_id = history_store.new_id()
    st.session_state.needs_restore = True


def _clear_chat():
    history_store.delete(st.session_state.conv_id)
    _new_chat()


def _open_chat(conv_id):
    st.session_state.conv_id = conv_id
    st.session_state.messages = history_store.load(conv_id)
    st.session_state.needs_restore = True


def _delete_chat(conv_id):
    history_store.delete(conv_id)
    if conv_id == st.session_state.conv_id:
        _new_chat()


with st.sidebar:
    st.header("Controls")
    st.button("➕ New chat", on_click=_new_chat, use_container_width=True)
    st.button("Clear conversation", on_click=_clear_chat, use_container_width=True)

    st.subheader("Conversation history")
    saved = history_store.list_conversations()
    if not saved:
        st.caption("No saved conversations yet.")
    for conv in saved:
        col_open, col_del = st.columns([5, 1])
        is_current = conv["id"] == st.session_state.conv_id
        col_open.button(
            ("▶ " if is_current else "") + conv["title"],
            key=f"open_{conv['id']}",
            on_click=_open_chat,
            args=(conv["id"],),
            help=f"Last updated {conv['updated'].replace('T', ' ')} UTC",
            use_container_width=True,
        )
        col_del.button("🗑", key=f"del_{conv['id']}", on_click=_delete_chat, args=(conv["id"],))
    st.divider()
    if st.button("Re-ingest documents"):
        try:
            with st.spinner("Ingesting..."):
                docs, chunks = ingest()
            st.cache_resource.clear()
            st.session_state.pop("assistant", None)
            st.success(f"Ingested {docs} documents ({chunks} chunks).")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")
    st.caption(f"Documents folder: `{config.DOCS_DIR.name}/`")

try:
    if "assistant" not in st.session_state:
        # Separate instance per session so memory is not shared between users.
        from assistant import EmployeeAssistant
        st.session_state.assistant = EmployeeAssistant()
        st.session_state.needs_restore = True
    if st.session_state.pop("needs_restore", False):
        # Sync the LLM memory with the conversation being displayed.
        st.session_state.assistant.load_history(st.session_state.messages)
except Exception as e:
    st.error(f"Could not start the assistant: {e}\n\nRun `python ingest.py` first and set OPENAI_API_KEY in `.env`.")
    st.stop()

def _render_context(query, chunks):
    """Show the retrieved chunks behind an answer."""
    if not chunks:
        return
    with st.expander(f"Retrieved context ({len(chunks)})"):
        if query:
            st.caption(f"Standalone query: {query}")
        for c in chunks:
            st.markdown(f"**{c['source']}** (score {c['score']:.2f})")
            st.text(c["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.markdown("**Sources:**\n" + "\n".join(f"- {s}" for s in m["sources"]))
        _render_context(m.get("query", ""), m.get("chunks", []))

if prompt := st.chat_input("Ask about company policies..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = st.session_state.assistant.ask(prompt)
            st.markdown(result["answer"])
            if result["sources"]:
                st.markdown("**Sources:**\n" + "\n".join(f"- {s}" for s in result["sources"]))
            _render_context(result["query"], result["chunks"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "query": result["query"],
                    "chunks": result["chunks"],
                }
            )
            history_store.save(st.session_state.conv_id, st.session_state.messages)
            st.rerun()  # refresh the sidebar history list
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            traceback.print_exception(e)