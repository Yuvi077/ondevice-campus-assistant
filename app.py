"""Web page for the assistant. Run with: python -m streamlit run app.py"""
import streamlit as st

from assistant import CHAT_MODEL, Assistant, page_label

st.set_page_config(page_title="On-Device Campus Assistant")
st.title("On-Device Campus Assistant")
st.caption(f"Answers from the AICTE AI & Data Science curriculum. Runs on this laptop with {CHAT_MODEL}. "
           "No internet needed.")


@st.cache_resource(show_spinner="Reading the document (the first start takes longer)...")
def load(retrieval):
    return Assistant(retrieval=retrieval)


retrieval = st.sidebar.radio("Search method", ["hybrid", "vector"])
try:
    assistant = load(retrieval)
except Exception as error:
    st.error(f"Could not start. Is Ollama running, and are both models downloaded? ({error})")
    st.stop()

with st.form("ask"):
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Thinking on this laptop..."):
        result = assistant.ask(question)
    st.text(result["answer"])
    st.caption(f"Answered in {result['seconds']:.1f} seconds")
    st.subheader("Passages given to the model")
    for source in result["sources"]:
        label = f"[{source['number']}] {page_label(source['page'])}{' - cited' if source['cited'] else ''}"
        with st.expander(label, expanded=source["cited"]):
            st.text(f"{source['course']}\n\n{source['text']}")
