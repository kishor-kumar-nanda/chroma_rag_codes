"""
============================================================================
MODULE 2: NAIVE RAG PIPELINE (CHROMA EDITION)
============================================================================
The foundation of RAG — "Hello World" level.

Pipeline: Load Documents → Chunk → Embed → Store in Chroma → Retrieve → Generate

🔥 THE MODERN PATTERN:
    - Chroma as vector store (persistent, easy API, built-in embedding)
    - OpenAI embeddings (text-embedding-3-small for cost, 3-large for quality)
    - RecursiveCharacterTextSplitter (respects document structure)
    - LangChain LCEL for composable chains

🏢 ENTERPRISE REALITY CHECK:
    - This module uses langchain_chroma for LangChain integration
    - Same LCEL chain works with ANY vector store (swap Chroma → Qdrant = 2 lines change)
    - The RAG pipeline design is DB-agnostic — the intelligence is in the pipeline, not the DB

💀 THE TRASH LEGACY WAY:
    - Manual embedding + manual prompt construction
    - No chain composition (spaghetti code)
    - Hardcoded prompts with f-strings (no template reuse)
    - Synchronous everything (blocking I/O)
============================================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import (
    DirectoryLoader,
    UnstructuredMarkdownLoader,
    TextLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ============================================================================
# CONFIG
# ============================================================================
load_dotenv()

COLLECTION_NAME = "naive_rag_chroma"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4


# ============================================================================
# STEP 1: DOCUMENT LOADING
# ============================================================================


def load_documents(docs_dir: str) -> list:
    """
    Documents load karta hai directory se.

    LangChain has 160+ loaders. Yahan hum Markdown + Text use kar rahe hain.
    Production mein: S3, GCS, databases, APIs, Confluence, Notion se load karoge.
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    # Load Markdown files
    loader = DirectoryLoader(
        str(docs_path),
        glob="**/*.md",
        loader_cls=UnstructuredMarkdownLoader,
        show_progress=True,
        use_multithreading=True,
    )
    documents = loader.load()

    # Also load .txt files if any
    txt_loader = DirectoryLoader(
        str(docs_path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents.extend(txt_loader.load())

    print(f"✅ Loaded {len(documents)} documents from {docs_dir}")
    for doc in documents:
        print(f"   📄 {doc.metadata.get('source', 'unknown')} ({len(doc.page_content)} chars)")

    return documents


# ============================================================================
# STEP 2: CHUNKING
# ============================================================================


def chunk_documents(documents: list, chunk_size: int = CHUNK_SIZE,
                    chunk_overlap: int = CHUNK_OVERLAP) -> list:
    """
    Documents ko smaller chunks mein tod deta hai.

    RecursiveCharacterTextSplitter split order:
    1. "\\n\\n" (paragraphs) — pehle try karo
    2. "\\n" (newlines)
    3. ". " (sentences)
    4. " " (words)
    5. "" (characters) — last resort

    OVERLAP kyun zaroori hai:
    - Without overlap → chunk boundaries pe context lost hota hai
    - With overlap → boundary sentences dono chunks mein aate hain
    - Rule of thumb: 10-20% overlap (500 size → 50-100 overlap)
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    print(f"\n✅ Created {len(chunks)} chunks from {len(documents)} documents")
    print(f"   📏 Chunk size: {chunk_size} chars, Overlap: {chunk_overlap} chars")

    for i, chunk in enumerate(chunks[:3]):
        print(f"\n   --- Chunk {i+1} Preview ---")
        print(f"   Source: {chunk.metadata.get('source', 'N/A')}")
        print(f"   Content: {chunk.page_content[:150]}...")

    return chunks


# ============================================================================
# STEP 3: EMBED + STORE IN CHROMA
# ============================================================================
# Yahan Chroma + LangChain integration use kar rahe hain (langchain_chroma).
#
# KEY DIFFERENCE from Module 1:
# - Module 1 used raw chromadb client (low-level)
# - Here we use langchain_chroma.Chroma (high-level, integrates with chains)
#
# Chroma vs Qdrant (LangChain level):
# ┌──────────────────┬──────────────────────┬──────────────────────────┐
# │ Feature          │ Chroma (LangChain)   │ Qdrant (LangChain)       │
# ├──────────────────┼──────────────────────┼──────────────────────────┤
# │ Import           │ langchain_chroma     │ langchain_qdrant         │
# │ from_documents() │ ✅ Same API           │ ✅ Same API              │
# │ as_retriever()   │ ✅ Same API           │ ✅ Same API              │
# │ Persistence      │ persist_directory    │ location=":memory:"      │
# │ Collection       │ collection_name      │ collection_name          │
# └──────────────────┴──────────────────────┴──────────────────────────┘
# Notice: The LangChain API is ALMOST IDENTICAL. Swapping DBs = 2 lines.
# ============================================================================


def create_vector_store(chunks: list,
                        collection_name: str = COLLECTION_NAME,
                        persist_dir: str = "./chroma_naive_rag_db") -> Chroma:
    """
    Chunks ko embed karke Chroma mein store karta hai.

    Two ways to create:
    1. Chroma.from_documents() — Embed + store in one shot (first time)
    2. Chroma() — Connect to existing collection (subsequent runs)
    """
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Create vector store from documents (embeds + stores)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )

    print(f"\n✅ Created Chroma vector store")
    print(f"   📦 Collection: {collection_name}")
    print(f"   🧮 Embedding: {EMBEDDING_MODEL}")
    print(f"   💾 Persisted to: {persist_dir}")
    print(f"   📊 Stored {len(chunks)} vectors")

    return vector_store


# ============================================================================
# STEP 4: RETRIEVAL
# ============================================================================


def create_retriever(vector_store: Chroma, top_k: int = TOP_K):
    """
    Chroma vector store se retriever banata hai.

    search_type options:
    - "similarity" → Basic cosine similarity (default)
    - "mmr" → Maximum Marginal Relevance (diverse results)
    - "similarity_score_threshold" → Only return if score > threshold
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": top_k,
            # Advanced options:
            # "score_threshold": 0.7,  # Minimum similarity
            # "filter": {"source": "trusted_docs"},  # Metadata filter
        },
    )
    print(f"\n✅ Created retriever (top-{top_k} similarity search)")
    return retriever


# ============================================================================
# STEP 5: RAG CHAIN (GENERATION)
# ============================================================================

RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant. Answer the user's question
based ONLY on the following context. If the context doesn't contain enough
information to answer, say "I don't have enough information to answer this
question based on the provided documents."

CONTEXT:
{context}

USER QUESTION: {question}

INSTRUCTIONS:
1. Only use information from the provided context
2. If multiple chunks contain relevant info, synthesize them
3. If the context doesn't contain the answer, explicitly say so
4. Be concise but thorough
5. Reference the source material when possible

ANSWER:"""


def format_docs(docs: list) -> str:
    """Retrieved documents ko numbered context string mein format karta hai."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        formatted.append(f"[Chunk {i}] (Source: {source})\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def create_rag_chain(retriever, llm_model: str = LLM_MODEL):
    """
    LCEL (LangChain Expression Language) se RAG chain banata hai.

    LCEL FLOW:
    ┌──────────────┐    ┌───────────┐    ┌─────────┐    ┌────────┐
    │ User Query   │───▶│ Retriever │───▶│ Prompt  │───▶│  LLM   │───▶ Answer
    └──────────────┘    └───────────┘    └─────────┘    └────────┘
                         retrieves        formats        generates
                         top-k chunks     context+query  final answer

    YEH EXACT SAME CHAIN QDRANT KE SAATH BHI KAAM KAREGA.
    Sirf vector_store swap karna padega. Baaki sab same.
    """
    llm = ChatOpenAI(model=llm_model, temperature=0)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print(f"\n✅ Created RAG chain with {llm_model}")
    return rag_chain


# ============================================================================
# STEP 6: QUERY
# ============================================================================


def query_rag(chain, question: str, retriever=None, show_sources: bool = True) -> str:
    """
    RAG system ko query karta hai aur sources bhi dikhata hai.
    """
    print(f"\n{'='*70}")
    print(f"❓ QUESTION: {question}")
    print(f"{'='*70}")

    if show_sources and retriever:
        retrieved_docs = retriever.invoke(question)
        print(f"\n📚 Retrieved {len(retrieved_docs)} chunks:")
        for i, doc in enumerate(retrieved_docs, 1):
            source = doc.metadata.get("source", "Unknown")
            print(f"\n   [Chunk {i}] Source: {source}")
            print(f"   Preview: {doc.page_content[:200]}...")

    answer = chain.invoke(question)
    print(f"\n💡 ANSWER:\n{answer}")
    print(f"{'='*70}\n")

    return answer


# ============================================================================
# MAIN: COMPLETE PIPELINE
# ============================================================================


def run_naive_rag_pipeline():
    """
    Complete Naive RAG pipeline — end-to-end with Chroma.
    """
    print("\n" + "=" * 70)
    print("🚀 MODULE 2: NAIVE RAG PIPELINE (CHROMA EDITION)")
    print("=" * 70)

    # --- Pipeline Setup ---
    docs_dir = Path(__file__).parent.parent / "data" / "sample_docs"
    documents = load_documents(str(docs_dir))
    chunks = chunk_documents(documents)
    vector_store = create_vector_store(chunks)
    retriever = create_retriever(vector_store)
    rag_chain = create_rag_chain(retriever)

    # --- Test Queries ---
    test_questions = [
        "What is RAG and why does it matter?",
        "What are the different chunking strategies and their trade-offs?",
        "How does reranking improve retrieval quality?",
        "What are the key differences between vector databases?",
        # Should trigger "I don't know":
        "What is the capital of France?",
    ]

    results = []
    for question in test_questions:
        answer = query_rag(rag_chain, question, retriever)
        results.append({"question": question, "answer": answer})

    # --- Summary ---
    print("\n" + "=" * 70)
    print("📊 PIPELINE SUMMARY")
    print("=" * 70)
    print(f"   📄 Documents loaded: {len(documents)}")
    print(f"   ✂️  Chunks created:   {len(chunks)}")
    print(f"   🧮 Embedding model:  {EMBEDDING_MODEL}")
    print(f"   🗄️  Vector store:     ChromaDB (persistent)")
    print(f"   🤖 LLM model:        {LLM_MODEL}")
    print(f"   📏 Chunk size:        {CHUNK_SIZE}")
    print(f"   🔄 Chunk overlap:     {CHUNK_OVERLAP}")
    print(f"   🎯 Top-K retrieval:   {TOP_K}")
    print(f"   ❓ Questions asked:   {len(test_questions)}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_naive_rag_pipeline()
