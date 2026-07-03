"""
============================================================================
MODULE 4A: MULTI-QUERY RETRIEVAL + HyDE (CHROMA EDITION)
============================================================================
Naive RAG fails when user queries are vague or complex.
Multi-Query + HyDE fix this by transforming the query BEFORE retrieval.

🔥 MULTI-QUERY PATTERN:
    User query → LLM generates 3-5 variations → Search each → Merge + Dedupe
    "What's RAG?" → ["How does RAG work?", "RAG architecture explained",
                      "Retrieval augmented generation benefits"]

🔥 HyDE PATTERN (Hypothetical Document Embeddings):
    User query → LLM generates hypothetical ANSWER → Embed THAT → Search
    Query-document gap eliminated because hypothetical answer "speaks the
    same language" as stored documents.

🏢 ENTERPRISE REALITY CHECK:
    - Multi-Query works identically with ANY vector DB
    - HyDE adds 1 extra LLM call (~200ms latency) — worth it for complex queries
    - Production systems combine both: Multi-Query + HyDE + Reranking
============================================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


# ============================================================================
# SETUP: Create Chroma vector store from docs
# ============================================================================


def setup_chroma_store(docs_dir: str = None) -> Chroma:
    """
    Shared setup — documents load karke Chroma mein store karta hai.
    """
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")

    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="advanced_retrieval",
    )
    print(f"✅ Chroma store ready: {len(chunks)} chunks indexed")
    return vector_store


# ============================================================================
# TECHNIQUE 1: MULTI-QUERY RETRIEVAL
# ============================================================================
# Problem: User query "What is RAG?" might miss chunks about
#          "retrieval augmented generation" or "knowledge-grounded LLMs"
#
# Solution: LLM generates multiple query perspectives, search each, merge.
#
# This is VECTOR-DB AGNOSTIC — works same with Qdrant, Pinecone, Weaviate.
# ============================================================================


def demo_multi_query_retrieval(vector_store: Chroma):
    """
    Multi-Query Retrieval:
    1 user query → LLM generates 3 variations → search each → merge + dedupe

    Kyun use karte hain?
    → Different phrasings = different semantic spaces covered
    → Ambiguous queries ko multiple angles se handle karta hai
    → 2-3x better recall than single query
    """
    print("\n" + "=" * 70)
    print("🔍 MULTI-QUERY RETRIEVAL")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    base_retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # MultiQueryRetriever auto-generates query variations
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )

    # Test with a query
    question = "What are the best practices for chunking documents in RAG?"
    print(f"\n❓ Original Query: {question}")

    # Get the generated query variations (for debugging)
    from langchain.retrievers.multi_query import _DEFAULT_QUERY_PROMPT
    print(f"\n📝 LLM will generate multiple perspectives of this query...")

    docs = multi_query_retriever.invoke(question)
    print(f"\n📚 Retrieved {len(docs)} unique chunks (merged + deduplicated)")
    for i, doc in enumerate(docs, 1):
        print(f"\n   [Chunk {i}] {doc.page_content[:150]}...")

    return multi_query_retriever


# ============================================================================
# TECHNIQUE 2: HyDE (Hypothetical Document Embeddings)
# ============================================================================
# Problem: User query "How to chunk?" is SHORT and QUESTION-style.
#          Documents are LONG and DECLARATIVE-style.
#          Query-document semantic gap = poor retrieval.
#
# Solution: LLM generates a hypothetical ANSWER first.
#           Embed that answer (which looks like a document).
#           Search with document-like embedding = better match.
#
# 🏢 ENTERPRISE NOTE:
#   - HyDE adds ~200-500ms latency (1 extra LLM call)
#   - Worth it for asymmetric search (questions vs documents)
#   - NOT worth it if queries are already document-like (keyword search)
# ============================================================================


def demo_hyde_retrieval(vector_store: Chroma):
    """
    HyDE: Generate hypothetical answer → Embed → Search

    Flow:
    "How to chunk?" → LLM generates: "Chunking is the process of splitting
    documents into smaller pieces. Common strategies include fixed-size,
    recursive, and semantic chunking..." → Embed THIS → Search

    Result: Search with a document-like embedding instead of a question-like one.
    """
    print("\n" + "=" * 70)
    print("🔍 HyDE (HYPOTHETICAL DOCUMENT EMBEDDINGS)")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Step 1: Generate hypothetical document
    hyde_prompt = ChatPromptTemplate.from_template(
        """You are an AI engineering expert. Write a short, factual paragraph
        that directly answers this question. Write as if it's part of a
        technical document, not a conversation.

        Question: {question}

        Technical paragraph:"""
    )

    hyde_chain = hyde_prompt | llm | StrOutputParser()

    question = "What makes Qdrant better than other vector databases?"
    print(f"\n❓ Original Query: {question}")

    # Generate hypothetical answer
    hypothetical_doc = hyde_chain.invoke({"question": question})
    print(f"\n📝 Hypothetical Document (LLM-generated):")
    print(f"   {hypothetical_doc[:200]}...")

    # Step 2: Embed the hypothetical doc and search
    # This is now document-like, so it matches better with stored documents
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # Search with hypothetical doc instead of original question
    docs_with_hyde = vector_store.similarity_search(hypothetical_doc, k=4)
    print(f"\n📚 HyDE Retrieved {len(docs_with_hyde)} chunks:")
    for i, doc in enumerate(docs_with_hyde, 1):
        print(f"   [Chunk {i}] {doc.page_content[:150]}...")

    # Compare: search with original question
    docs_without_hyde = vector_store.similarity_search(question, k=4)
    print(f"\n📚 WITHOUT HyDE (original query): {len(docs_without_hyde)} chunks")
    for i, doc in enumerate(docs_without_hyde, 1):
        print(f"   [Chunk {i}] {doc.page_content[:150]}...")

    return docs_with_hyde


# ============================================================================
# TECHNIQUE 3: CONTEXTUAL RETRIEVAL (Anthropic Style)
# ============================================================================
# Problem: When you chunk documents, chunks LOSE their surrounding context.
#          "24 days" means nothing without knowing it's about leave policy.
#
# Solution: Before embedding, prepend context to each chunk.
#           "This chunk is from the HR Leave Policy document, Section 2..."
#
# 🏢 ENTERPRISE NOTE:
#   - This is an INDEXING-TIME optimization (done once, not per query)
#   - Adds LLM cost during indexing but improves retrieval permanently
#   - Anthropic claims 49% improvement in retrieval accuracy
# ============================================================================


def demo_contextual_retrieval(vector_store: Chroma):
    """
    Contextual Retrieval: Enrich chunks with document context before embedding.

    Before: "24 days of paid leave per year"
    After:  "[From: HR Leave Policy 2025, Section: Annual Leave]
             All employees get 24 days of paid leave per year."
    """
    print("\n" + "=" * 70)
    print("🔍 CONTEXTUAL RETRIEVAL (Anthropic Pattern)")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Simulate contextual enrichment
    context_prompt = ChatPromptTemplate.from_template(
        """You are given a chunk from a larger document. Generate a SHORT
        context prefix (1-2 sentences) that explains where this chunk comes
        from and what it's about. This will be prepended to the chunk before
        embedding to improve retrieval.

        Full Document Title: {doc_title}
        Chunk: {chunk_text}

        Context prefix (be specific and factual):"""
    )

    context_chain = context_prompt | llm | StrOutputParser()

    # Example chunks that lose context when isolated
    sample_chunks = [
        {"title": "AI Engineering Guide", "text": "24 days of paid leave per year. Unused leave can be carried forward."},
        {"title": "AI Engineering Guide", "text": "Uses embeddings to detect where the meaning shifts. Groups consecutive sentences."},
        {"title": "AI Engineering Guide", "text": "Written in Rust, handles millions of vectors efficiently."},
    ]

    print("\n📝 Enriching chunks with context...")
    for chunk in sample_chunks:
        context = context_chain.invoke({
            "doc_title": chunk["title"],
            "chunk_text": chunk["text"],
        })
        enriched = f"[CONTEXT: {context}]\n{chunk['text']}"
        print(f"\n   BEFORE: {chunk['text'][:80]}...")
        print(f"   AFTER:  {enriched[:120]}...")

    print("\n💡 In production: enrich ALL chunks at indexing time, then store in Chroma.")
    print("   This is a one-time cost that permanently improves retrieval quality.")


# ============================================================================
# TECHNIQUE 4: RERANKING (Cross-Encoder)
# ============================================================================
# Problem: Embedding similarity (bi-encoder) is FAST but SHALLOW.
#          It compares vectors independently, missing subtle relationships.
#
# Solution: First retrieve top-20 with fast vector search.
#           Then rerank with cross-encoder that sees query+doc TOGETHER.
#           Return top-4 from reranked list.
#
# 🏢 ENTERPRISE NOTE:
#   - Reranking is the SINGLE BIGGEST quality improvement you can add
#   - Works with ANY vector DB — it's a post-retrieval step
#   - Cohere Rerank API is the easiest production option
#   - Cross-encoders (sentence-transformers) for self-hosted
# ============================================================================


def demo_reranking(vector_store: Chroma):
    """
    Two-stage retrieval: Fast vector search (recall) → Cross-encoder rerank (precision)

    Stage 1: Chroma similarity_search(k=20) → Cast wide net
    Stage 2: Cross-encoder scores each (query, doc) pair → Pick best 4
    """
    print("\n" + "=" * 70)
    print("🔍 RERANKING (Cross-Encoder)")
    print("=" * 70)

    from sentence_transformers import CrossEncoder

    # Stage 1: Retrieve many candidates from Chroma
    question = "How does reranking improve RAG quality?"
    candidates = vector_store.similarity_search(question, k=10)
    print(f"\n❓ Query: {question}")
    print(f"📚 Stage 1 — Retrieved {len(candidates)} candidates from Chroma")

    # Stage 2: Rerank with cross-encoder
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Score each (query, document) pair
    pairs = [(question, doc.page_content) for doc in candidates]
    scores = cross_encoder.predict(pairs)

    # Sort by score (higher = more relevant)
    scored_docs = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )

    print(f"\n📊 Stage 2 — Reranked results (top 4):")
    for i, (score, doc) in enumerate(scored_docs[:4], 1):
        print(f"\n   [{i}] Score: {score:.4f}")
        print(f"       {doc.page_content[:150]}...")

    print(f"\n📊 Dropped results (low relevance):")
    for i, (score, doc) in enumerate(scored_docs[4:], 5):
        print(f"   [{i}] Score: {score:.4f} — {doc.page_content[:80]}...")

    print("\n💡 Notice: Reranking often promotes highly relevant but lower-similarity docs")
    print("   and demotes high-similarity but topically irrelevant ones.")


# ============================================================================
# RUN ALL DEMOS
# ============================================================================


def run_advanced_retrieval():
    """Complete advanced retrieval module."""
    print("\n" + "=" * 70)
    print("🚀 MODULE 4: ADVANCED RETRIEVAL TECHNIQUES (CHROMA)")
    print("=" * 70)

    vector_store = setup_chroma_store()

    demo_multi_query_retrieval(vector_store)
    demo_hyde_retrieval(vector_store)
    demo_contextual_retrieval(vector_store)
    demo_reranking(vector_store)

    print("\n" + "=" * 70)
    print("✅ ALL ADVANCED RETRIEVAL TECHNIQUES COVERED!")
    print("=" * 70)
    print("""
    📋 Technique Summary:
    ┌──────────────────────┬────────────────────────┬───────────────────────┐
    │ Technique            │ When to Use            │ Latency Impact        │
    ├──────────────────────┼────────────────────────┼───────────────────────┤
    │ Multi-Query          │ Ambiguous/complex Qs   │ +1 LLM call (~300ms) │
    │ HyDE                 │ Question↔Doc gap        │ +1 LLM call (~300ms) │
    │ Contextual Retrieval │ Context-poor chunks    │ +0 (indexing-time)   │
    │ Reranking            │ ALWAYS                 │ +50-100ms            │
    └──────────────────────┴────────────────────────┴───────────────────────┘
    """)


if __name__ == "__main__":
    run_advanced_retrieval()
