
import streamlit as st

from langchain_chroma import Chroma
from langchain_ollama import (
    OllamaEmbeddings,
    ChatOllama,
)

st.title("AI VLSI Fault Detection Assistant")

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding,
)

retriever = db.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="gemma2:2b")

question = st.text_input("Ask about VLSI Faults")

if st.button("Search"):

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a VLSI expert.

Use only the context below.

Context:

{context}

Question:

{question}

Answer clearly.
"""

    response = llm.invoke(prompt)

    st.write("### Answer")

    st.write(response.content)