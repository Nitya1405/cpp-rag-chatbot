import pandas as pd # read csv file

from langchain_core.documents import Document  #to build documents from the dataset
from langchain_chroma import Chroma #vector database
from langchain_ollama import OllamaEmbeddings #convert text to vector embeddings

df = pd.read_csv("VLSI_fault_dataset.csv")

docs = []

for _, row in df.iterrows():

    text = "\n".join(
        [f"{col}: {row[col]}" for col in df.columns]
    )

    docs.append(Document(page_content=text))

embedding = OllamaEmbeddings(
    model="nomic-embed-text" # Specify the embedding model
)

db = Chroma.from_documents(
    docs,
    embedding,
    persist_directory="chroma_db" # Specify the directory to persist the vector database
)

print("Vector DB Created Successfully")