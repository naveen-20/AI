import os
from pathlib import Path
from time import perf_counter

import streamlit as st
from langchain_core.documents import Document

from src.config.config import Config
from src.document_ingestion.data_preprocessor import DocumentProcessor
from src.graph_builder.graph import GraphBuilder
from src.vectorstore.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_ROOT / "data" / "Text"

st.set_page_config(
    page_title="Lending · Policy Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #18251f;
        --muted: #68766e;
        --green: #1d6048;
        --mint: #e9f4ed;
        --line: #e4ebe6;
        --paper: #fbfcfa;
    }
    *, *::before, *::after {
        color: #000 !important;
    }
    html, body, [class*="css"] {
        font-family: 'Avenir Next', Avenir, sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(221, 239, 225, .52), transparent 33rem),
            var(--paper);
    }
    [data-testid="stSidebar"] {
        background: #f3f7f3;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    .brand {
        color: var(--green);
        font-family: 'Avenir Next', Avenir, sans-serif;
        font-size: .82rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .hero-title {
        font-family: 'Avenir Next', Avenir, sans-serif;
        font-size: clamp(2rem, 4vw, 3.2rem);
        font-weight: 800;
        letter-spacing: -.055em;
        line-height: 1.08;
        margin: .5rem 0 .75rem;
    }
    .hero-copy { color: var(--muted); font-size: 1.05rem; max-width: 47rem; }
    .eyebrow {
        color: var(--green);
        font-size: .74rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: rgba(255, 255, 255, .86);
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 25px rgba(27, 52, 39, .035);
    }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: var(--mint);
        border-color: #d8e9dc;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: #fff;
    }
    div.stButton > button {
        border: 1px solid #dbe7dd;
        border-radius: 14px;
        background: rgba(255,255,255,.78);
        color: var(--ink);
        text-align: left;
        white-space: normal;
        min-height: 4.5rem;
        transition: border-color .15s ease, transform .15s ease;
    }
    div.stButton > button:hover {
        border-color: #83ad91;
        color: var(--green);
        transform: translateY(-1px);
    }
    [data-testid="stChatInput"] {
        border-color: #cddbd0;
        border-radius: 18px;
    }
    .stCaption { color: var(--muted); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def build_graph() -> GraphBuilder:
    if not DATA_DIRECTORY.is_dir():
        raise FileNotFoundError(f"Policy documents folder was not found: {DATA_DIRECTORY}")

    processor = DocumentProcessor()
    documents = processor.text_loader(DATA_DIRECTORY)
    if not documents:
        raise RuntimeError(f"No .txt policy documents were found in {DATA_DIRECTORY}")

    chunks = processor.split_documents(documents)
    retriever = VectorStore().create_retriever(chunks)
    return GraphBuilder(llm=Config().get_llm(), retriever=retriever)


def render_references(chunks: list[Document]) -> None:
    with st.expander(f"📚 Retrieved references · {len(chunks)}", expanded=False):
        if not chunks:
            st.caption("No reference chunks were returned for this answer.")
            return

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.metadata or {}
            filename = metadata.get("source_file", "Policy document")
            chunk_id = metadata.get("Chunk_id") or f"{filename} · chunk {index}"
            st.markdown(f"**Reference {index}**")
            st.caption(f"{filename}  ·  {chunk_id}")
            st.write(chunk.page_content)
            if index < len(chunks):
                st.divider()


with st.sidebar:
    st.markdown('<div class="brand">🔎 Lending</div>', unsafe_allow_html=True)
    st.markdown("### Policy assistant")
    st.write(
        "Ask a question about the lending policies. Answers are grounded in the "
        "retrieved policy passages shown with each response."
    )
    st.divider()
    st.markdown("**In this workspace**")
    st.caption("Six lending policy documents · answers with source passages")
    st.caption("The first question builds the local search index, so its response time includes setup.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("For internal policy research. Always verify important decisions against the source policy.")

st.markdown('<div class="eyebrow">Your lending policy companion</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Clear answers.<br>Grounded in policy.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">Ask a question about lending, underwriting, fees, or compliance. '
    'Every answer comes with the passages used to create it.</div>',
    unsafe_allow_html=True,
)
st.write("")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🌿" if message["role"] == "assistant" else "👤"):
        if message["role"] == "assistant":
            st.markdown(message["answer"])
            st.caption(f"⏱️ Response time: **{message['response_time']:.2f} seconds**")
            render_references(message["references"])
        else:
            st.markdown(message["content"])

suggested_question = None
if not st.session_state.messages:
    st.markdown("#### Try asking")
    suggestions = [
        "How long does an applicant have to request reconsideration?",
        "What fees may be charged for a personal loan?",
        "What are the key mortgage underwriting requirements?",
    ]
    columns = st.columns(len(suggestions))
    for column, question in zip(columns, suggestions):
        if column.button(question, use_container_width=True):
            suggested_question = question

prompt = st.chat_input("Ask a question about the lending policies…")
prompt = prompt or suggested_question

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🌿"):
        with st.spinner("Searching policy documents and preparing your answer…"):
            started_at = perf_counter()
            if not os.getenv("GROQ_API_KEY"):
                st.error("GROQ_API_KEY is not set. Add it to your environment or .env file, then try again.")
                st.stop()

            graph_builder = build_graph()
            result = graph_builder.run(question=prompt)
            elapsed = perf_counter() - started_at
            answer = result.get("answer") or "No answer was generated. Please try rephrasing your question."
            references = result.get("context", [])

        st.markdown(answer)
        st.caption(f"⏱️ Response time: **{elapsed:.2f} seconds**")
        render_references(references)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "answer": answer,
            "response_time": elapsed,
            "references": references,
        }
    )
