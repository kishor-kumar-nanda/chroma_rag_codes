"""
============================================================================
MODULE 5: HYBRID SEARCH — DENSE + SPARSE RETRIEVAL (CHROMA EDITION)
============================================================================
Dense search (embeddings) catches MEANING but misses EXACT TERMS.
Sparse search (BM25/TF-IDF) catches EXACT TERMS but misses MEANING.

Hybrid = best of both worlds.

🔥 THE PATTERN:
    Query → [Dense Retriever (Chroma)] → semantic results
    Query → [Sparse Retriever (BM25)]  → keyword results
    → EnsembleRetriever merges both with configurable weights

🏢 ENTERPRISE REALITY CHECK:
    ┌──────────────────┬────────────────────────────┬────────────────────────┐
    │ Feature          │ Chroma                     │ Qdrant / Weaviate      │
    ├──────────────────┼────────────────────────────┼────────────────────────┤
    │ Native Hybrid    │ ❌ No sparse vectors        │ ✅ Dense + Sparse       │
    │ Workaround       │ EnsembleRetriever (2 DBs)  │ Single query, one DB   │
    │ Performance      │ 2 searches + merge         │ 1 fused search         │
    │ Complexity       │ More code, more infra      │ Built-in               │
    └──────────────────┴────────────────────────────┴────────────────────────┘

    Enterprise teams needing native hybrid search use Qdrant or Weaviate.
    But LangChain's EnsembleRetriever makes Chroma hybrid search work fine
    for most use cases (< 1M documents).
============================================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


def setup_hybrid_system(docs_dir: str = None):
    """
    Hybrid search setup: Chroma (dense) + BM25 (sparse)

    Dense Retriever (Chroma):
    - Embeds query → cosine similarity → finds semantically similar docs
    - Great for: "Tell me about server monitoring" (concept match)
    - Weak for: "nginx error 502" (exact term match)

    Sparse Retriever (BM25):
    - Word frequency matching (TF-IDF variant)
    - Great for: "nginx error 502" (exact keyword match)
    - Weak for: "Tell me about server monitoring" (needs exact words)
    """
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")

    # Load and chunk documents
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # --- Dense Retriever: Chroma + OpenAI Embeddings ---
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    chroma_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="hybrid_search",
    )
    dense_retriever = chroma_store.as_retriever(search_kwargs={"k": 4})
    print(f"✅ Dense retriever (Chroma + OpenAI) initialized: {len(chunks)} chunks")

    # --- Sparse Retriever: BM25 ---
    # BM25 is a classical information retrieval algorithm
    # It ranks documents based on term frequency and document length
    # No embeddings needed — pure keyword matching
    sparse_retriever = BM25Retriever.from_documents(chunks)
    sparse_retriever.k = 4
    print("✅ Sparse retriever (BM25) initialized")

    return chroma_store, dense_retriever, sparse_retriever, chunks


def demo_individual_retrievers(dense_retriever, sparse_retriever):
    """
    Dense vs Sparse separately run karke compare karta hai.
    Isse samajh aayega ki dono kahan strong aur kahan weak hain.
    """
    print("\n" + "=" * 70)
    print("🔍 DENSE vs SPARSE — Side by Side Comparison")
    print("=" * 70)

    queries = [
        "What are embeddings and how do they work?",          # Conceptual → Dense wins
        "text-embedding-3-small dimensions 1536",              # Exact terms → Sparse wins
        "Why does RAG reduce hallucinations?",                 # Conceptual → Dense wins
        "FAISS ChromaDB Qdrant Pinecone Weaviate comparison",  # Multiple exact terms → Sparse wins
    ]

    for query in queries:
        print(f"\n❓ Query: {query}")

        dense_docs = dense_retriever.invoke(query)
        sparse_docs = sparse_retriever.invoke(query)

        print(f"   🔵 Dense (Chroma): {len(dense_docs)} docs")
        if dense_docs:
            print(f"      Top: {dense_docs[0].page_content[:100]}...")

        print(f"   🟡 Sparse (BM25):  {len(sparse_docs)} docs")
        if sparse_docs:
            print(f"      Top: {sparse_docs[0].page_content[:100]}...")


def demo_ensemble_retriever(dense_retriever, sparse_retriever):
    """
    EnsembleRetriever = Dense + Sparse combined with Reciprocal Rank Fusion.

    Weights control the balance:
    - [0.5, 0.5] → Equal weight to both (balanced, default)
    - [0.7, 0.3] → More weight on dense (semantic-heavy queries)
    - [0.3, 0.7] → More weight on sparse (keyword-heavy queries)

    Reciprocal Rank Fusion (RRF):
    For each doc, score = sum(1 / (k + rank_in_each_retriever))
    Where k = 60 (constant to prevent overweighting top-1)
    """
    print("\n" + "=" * 70)
    print("🔍 ENSEMBLE RETRIEVER (HYBRID SEARCH)")
    print("=" * 70)

    # --- Balanced weights (50/50) ---
    ensemble_balanced = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.5, 0.5],
    )

    # --- Dense-heavy weights (70/30) ---
    ensemble_dense_heavy = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.7, 0.3],
    )

    # --- Sparse-heavy weights (30/70) ---
    ensemble_sparse_heavy = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.3, 0.7],
    )

    # Test with different query types
    test_cases = [
        {
            "query": "What techniques improve RAG pipeline quality?",
            "type": "conceptual",
            "expected_winner": "dense-heavy",
        },
        {
            "query": "Qdrant Rust HNSW cosine similarity filtering",
            "type": "keyword-heavy",
            "expected_winner": "sparse-heavy",
        },
    ]

    for tc in test_cases:
        query = tc["query"]
        print(f"\n❓ Query ({tc['type']}): {query}")

        balanced_docs = ensemble_balanced.invoke(query)
        dense_heavy_docs = ensemble_dense_heavy.invoke(query)
        sparse_heavy_docs = ensemble_sparse_heavy.invoke(query)

        print(f"   ⚖️ Balanced [0.5/0.5]:     {len(balanced_docs)} docs — Top: {balanced_docs[0].page_content[:80]}...")
        print(f"   🔵 Dense-heavy [0.7/0.3]:   {len(dense_heavy_docs)} docs — Top: {dense_heavy_docs[0].page_content[:80]}...")
        print(f"   🟡 Sparse-heavy [0.3/0.7]:  {len(sparse_heavy_docs)} docs — Top: {sparse_heavy_docs[0].page_content[:80]}...")
        print(f"   💡 Expected best: {tc['expected_winner']}")


def demo_hybrid_rag_chain(dense_retriever, sparse_retriever):
    """
    Complete Hybrid RAG chain — EnsembleRetriever → Prompt → LLM → Answer
    """
    print("\n" + "=" * 70)
    print("🔍 COMPLETE HYBRID RAG CHAIN")
    print("=" * 70)

    # Create ensemble
    hybrid_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.5, 0.5],
    )

    # Build RAG chain
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """Answer based ONLY on the following context. If you can't answer
        from the context, say so.

        Context: {context}
        Question: {question}

        Answer:"""
    )

    def format_docs(docs):
        return "\n\n---\n\n".join([
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in docs
        ])

    chain = (
        {"context": hybrid_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    question = "What are the key differences between Qdrant and FAISS for vector search?"
    print(f"\n❓ Query: {question}")

    # Show retrieved docs
    docs = hybrid_retriever.invoke(question)
    print(f"\n📚 Hybrid retrieved {len(docs)} chunks:")
    for i, doc in enumerate(docs, 1):
        print(f"   [{i}] {doc.page_content[:100]}...")

    # Generate answer
    answer = chain.invoke(question)
    print(f"\n💡 Answer:\n{answer}")


# ============================================================================
# RUN
# ============================================================================


def run_hybrid_search():
    """Complete hybrid search module."""
    print("\n" + "=" * 70)
    print("🚀 MODULE 5: HYBRID SEARCH (DENSE + SPARSE)")
    print("=" * 70)

    chroma_store, dense_ret, sparse_ret, chunks = setup_hybrid_system()

    demo_individual_retrievers(dense_ret, sparse_ret)
    demo_ensemble_retriever(dense_ret, sparse_ret)
    demo_hybrid_rag_chain(dense_ret, sparse_ret)

    print("\n" + "=" * 70)
    print("✅ HYBRID SEARCH COMPLETE!")
    print("=" * 70)
    print("""
    📋 Key Takeaways:
    1. Dense (embeddings) → Great for conceptual/semantic queries
    2. Sparse (BM25) → Great for exact term/keyword queries
    3. Hybrid (Ensemble) → Best of both worlds
    4. Tune weights based on your query distribution
    5. Chroma doesn't support native hybrid → use EnsembleRetriever
    6. Qdrant/Weaviate support native hybrid in one query (faster at scale)
    """)


if __name__ == "__main__":
    run_hybrid_search()
