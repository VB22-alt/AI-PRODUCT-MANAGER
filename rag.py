import os
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT/"docs"
DB_DIR=PROJECT_ROOT/"outputs"/"chroma_db"
COLLECTION_NAME="shopsphere_knowledge"

#Creating the embedding model
def get_embeddings():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY is missing from your .env file.")

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

#create or reopen the persistent vector store
def get_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DB_DIR),
    )

#load text from markdown and txt files
def load_documents():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Knowledge folder not found: {DOCS_DIR}")
    
    documents=[]

    for path in sorted(DOCS_DIR.rglob("*")):
        if path.suffix.lower() not in {".md",".txt"}:
            continue

        if not path.is_file():
            continue

        content=path.read_text(encoding="utf-8").strip()

        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": str(path.relative_to(PROJECT_ROOT))
                    },
                )
            )
    if not documents:
        raise ValueError("No usable .md or .txt documents found in docs/.")
    return documents

#splitting long documents into smaller chunks
def split_documents(documents):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        add_start_index=True
    )

    return splitter.split_documents(documents)

#Index documents in chunks
def index_documents():
    documents=load_documents()
    chunks=split_documents(documents)

    vector_store=get_vector_store()

    # Stable IDs prevent duplicate chunks when indexing again
    chunk_ids=[]
    for chunk in chunks:
        identity=(
            chunk.metadata["source"]
            + "|"
            + str(chunk.metadata.get("start_index",0))
            + "|"
            + chunk.page_content
        )

        chunk_ids.append(
            hashlib.sha256(identity.encode("utf-8")).hexdigest()
        )


        #Chroma adds or updates chunks using their stable IDs
        chunk_ids = [
            f"chunk_{i}"
            for i in range(len(chunks))
        ]

        # Verify that every chunk has one ID.
        assert len(chunks) == len(chunk_ids), (
        f"Mismatch: {len(chunks)} chunks but "
        f"{len(chunk_ids)} IDs."
        )
        vector_store.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        return {
            "document_count" : len(documents),
            "chunk_count" : len(chunks),
            "sources" : sorted({
                doc.metadata["source"] for doc in documents
            }),
        }

#Retrieve relevant documents chunks
def retrieve_documents(question,k=4):
    if not question.strip():
        raise ValueError("Enter a question to search the knowledge base.")

    vector_store=get_vector_store()

    return vector_store.similarity_search(
        question, 
        k=k
    )

#Ask gemini using the retrieved context
def answer_question(question):
    documents = retrieve_documents(question)

    if not documents:
        return {
            "answer": (
                "I could not find relevant information in the "
                "available knowledge base."
            ),
            "sources": [],
        }

    context_parts = []

    for doc in documents:
        source = doc.metadata.get("source", "Unknown source")

        context_parts.append(
            f"Source: {source}\n"
            f"Content:\n{doc.page_content}"
        )

    context = "\n\n---\n\n".join(context_parts)

    llm = ChatGoogleGenerativeAI(
        model=("gemini-3.8-flash"),
        temperature=0.2,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are the ShopSphere product knowledge assistant.

            Answer the user's question using the supplied retrieved
            documents as your evidence.

            Rules:
            - Do not invent company policies or product capabilities.
            - If the documents do not contain the answer, say so.
            - Distinguish documented facts from recommendations.
            - If documents leave a decision unresolved, explain that.
            - Refer to relevant source filenames in your answer.
            """
        ),
        (
            "human",
            """
            Retrieved document excerpts:

            {context}

            User question:
            {question}

            Answer using the supplied excerpts.
            """
        ),
    ])

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question,
    })

    sources = sorted({
        doc.metadata.get("source", "Unknown source")
        for doc in documents
    })

    return {
        "answer": response.content,
        "sources": sources,
    }
