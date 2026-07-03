"""
============================================================================
MODULE 8: ADVANCED RAG PATTERNS — CUTTING EDGE TECHNIQUES
============================================================================
These are the patterns that separate Senior AI Engineers from juniors.
NOT in the Qdrant RAG_Mastery — this is BONUS content.

🔥 PATTERNS COVERED:

1. RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)
   → Hierarchical indexing: cluster chunks → summarize → build tree → search at any level

2. FLARE (Forward-Looking Active Retrieval)
   → Retrieve ONLY when LLM is uncertain during generation

3. STEP-BACK PROMPTING
   → Generalize query first → retrieve broader context → then answer specific question

4. SPECULATIVE RAG
   → Small model drafts answer → Large model verifies with full retrieval

🏢 ENTERPRISE REALITY CHECK:
    - These patterns are ALL vector-DB agnostic
    - RAPTOR needs more storage (summaries indexed alongside chunks)
    - FLARE reduces unnecessary retrieval calls (cost savings)
    - Speculative RAG reduces latency by 40-60%
============================================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()


def setup_chroma(docs_dir: str = None) -> tuple[Chroma, list]:
    """Shared setup returning both vector store and original chunks."""
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")

    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks, embedding=embeddings,
        collection_name="advanced_patterns",
    )
    print(f"✅ Chroma ready: {len(chunks)} chunks")
    return vector_store, chunks


# ============================================================================
# PATTERN 1: RAPTOR — HIERARCHICAL TREE-BASED RETRIEVAL
# ============================================================================
# Problem: Questions like "Give me a summary of the entire document" fail
#          with flat chunk retrieval. Top-4 chunks ≠ document summary.
#
# Solution: Build a TREE of summaries:
#   Level 0: Original chunks (leaf nodes)
#   Level 1: Cluster similar chunks → summarize each cluster
#   Level 2: Cluster level-1 summaries → summarize again
#   Level N: Single root summary
#
# During retrieval, search ALL levels → get both detail AND big picture.
#
# Paper: "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"
#        (Sarthi et al., 2024)
# ============================================================================


def demo_raptor(vector_store: Chroma, chunks: list):
    """
    RAPTOR: Build hierarchical summaries → index at multiple levels → retrieve.

    Level 0: "Qdrant is written in Rust and handles millions of vectors..."
    Level 1: "Vector databases like Qdrant, Pinecone, and Weaviate enable
              fast similarity search over embeddings..."
    Level 2: "AI Engineering relies on embedding-based retrieval systems
              to ground LLM responses in factual data..."

    Query "What is AI Engineering?" → matches Level 2 (big picture)
    Query "Qdrant vs FAISS" → matches Level 0 (specific detail)
    """
    print("\n" + "=" * 70)
    print("🌳 RAPTOR — HIERARCHICAL TREE RETRIEVAL")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # --- Step 1: Cluster chunks by similarity ---
    # In production, use KMeans/HDBSCAN on embeddings
    # Here we'll simulate with semantic grouping via LLM
    cluster_prompt = ChatPromptTemplate.from_template(
        """Given these document chunks, write a concise summary that captures
        the key themes across ALL of them. This summary will be indexed
        alongside the original chunks for hierarchical retrieval.

        Chunks:
        {chunks_text}

        Concise summary (2-3 sentences):"""
    )

    # Group chunks into clusters of ~5
    cluster_size = 5
    level_1_summaries = []

    print(f"\n   📊 Building Level 1 summaries from {len(chunks)} chunks...")
    for i in range(0, min(len(chunks), 20), cluster_size):
        cluster = chunks[i:i + cluster_size]
        cluster_text = "\n\n---\n\n".join([c.page_content for c in cluster])

        summary = (cluster_prompt | llm | StrOutputParser()).invoke({
            "chunks_text": cluster_text
        })

        level_1_doc = Document(
            page_content=summary,
            metadata={"level": 1, "chunk_range": f"{i}-{i+cluster_size}"},
        )
        level_1_summaries.append(level_1_doc)
        print(f"   [L1-{i//cluster_size + 1}] {summary[:100]}...")

    # --- Step 2: Create Level 2 summary (root) ---
    all_l1_text = "\n\n---\n\n".join([s.page_content for s in level_1_summaries])
    root_summary = (cluster_prompt | llm | StrOutputParser()).invoke({
        "chunks_text": all_l1_text
    })

    level_2_doc = Document(
        page_content=root_summary,
        metadata={"level": 2, "type": "root_summary"},
    )
    print(f"\n   [L2-ROOT] {root_summary[:100]}...")

    # --- Step 3: Add all levels to Chroma ---
    # Now the vector store has chunks at ALL levels
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    raptor_store = Chroma.from_documents(
        documents=chunks[:20] + level_1_summaries + [level_2_doc],
        embedding=embeddings,
        collection_name="raptor_tree",
    )
    print(f"\n   ✅ RAPTOR tree indexed: {len(chunks[:20])} L0 + {len(level_1_summaries)} L1 + 1 L2")

    # --- Step 4: Query at different levels ---
    test_queries = [
        ("What specific distance metrics does Qdrant support?", "Should match L0 (detail)"),
        ("What are the main topics covered in AI engineering?", "Should match L1/L2 (summary)"),
    ]

    for query, expected in test_queries:
        results = raptor_store.similarity_search(query, k=3)
        print(f"\n   ❓ Query: {query}")
        print(f"      Expected: {expected}")
        for r in results:
            level = r.metadata.get("level", 0)
            print(f"      [L{level}] {r.page_content[:100]}...")


# ============================================================================
# PATTERN 2: FLARE — FORWARD-LOOKING ACTIVE RETRIEVAL
# ============================================================================
# Problem: Standard RAG retrieves ONCE at the beginning, then generates.
#          For long answers, the initial retrieval might not cover everything.
#
# Solution: As the LLM generates, monitor confidence.
#           If confidence drops → pause → retrieve more → continue.
#
# Paper: "Active Retrieval Augmented Generation" (Jiang et al., 2023)
# ============================================================================


def demo_flare(vector_store: Chroma):
    """
    FLARE: Generate sentence by sentence → if uncertain → retrieve → continue.

    Real flow:
    LLM generates: "RAG systems use embedding models to..."  (confident ✅)
    LLM generates: "The latest version of ChromaDB supports..." (uncertain ❓)
    → PAUSE → Retrieve docs about ChromaDB versions
    → CONTINUE generating with new context
    """
    print("\n" + "=" * 70)
    print("🔦 FLARE — ACTIVE RETRIEVAL DURING GENERATION")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    question = "Explain the complete RAG pipeline and how each component can be optimized."
    print(f"\n❓ Query: {question}")

    # --- FLARE Simulation ---
    # Step 1: Generate initial partial answer
    initial_prompt = ChatPromptTemplate.from_template(
        """Start answering this question. Write only the first 2-3 sentences.
        If you're unsure about something, write [NEED_INFO: topic] as a placeholder.

        Question: {question}
        Partial answer:"""
    )

    partial = (initial_prompt | llm | StrOutputParser()).invoke({"question": question})
    print(f"\n   📝 Partial answer: {partial[:200]}...")

    # Step 2: Check for uncertainty markers
    if "[NEED_INFO" in partial:
        # Extract what info is needed
        import re
        needed = re.findall(r'\[NEED_INFO:\s*([^\]]+)\]', partial)
        print(f"\n   ⚠️ Uncertainty detected! Need info about: {needed}")

        # Retrieve for each uncertainty
        for topic in needed:
            new_docs = retriever.invoke(topic)
            new_context = "\n\n".join([d.page_content for d in new_docs])
            print(f"   🔍 Retrieved {len(new_docs)} docs for '{topic}'")

            # Continue generation with new context
            continue_prompt = ChatPromptTemplate.from_template(
                """Continue this answer using the new context:

                Previous: {partial}
                New context: {new_context}
                Original question: {question}

                Complete answer:"""
            )
            final = (continue_prompt | llm | StrOutputParser()).invoke({
                "partial": partial, "new_context": new_context, "question": question,
            })
            print(f"\n   💡 Completed answer: {final[:200]}...")
    else:
        print("   ✅ LLM was confident throughout — no active retrieval needed")

        # But let's still show the concept with confidence scoring
        confidence_prompt = ChatPromptTemplate.from_template(
            """Rate your confidence in each claim of this answer (0-10).
            For any claim below 7, mark it as [LOW_CONFIDENCE].

            Answer: {answer}
            Confidence assessment:"""
        )
        assessment = (confidence_prompt | llm | StrOutputParser()).invoke({
            "answer": partial
        })
        print(f"\n   📊 Confidence assessment: {assessment[:200]}...")


# ============================================================================
# PATTERN 3: STEP-BACK PROMPTING
# ============================================================================
# Problem: Specific questions are hard to retrieve for directly.
#          "What chunking strategy works best for legal contracts?"
#          → Might not find docs specifically about legal contracts.
#
# Solution: Step back to a more general question first:
#          "What are the different chunking strategies and their use cases?"
#          → Retrieve general info → Then answer the specific question
#
# Paper: "Take a Step Back: Evoking Reasoning via Abstraction" (Zheng et al., 2023)
# ============================================================================


def demo_step_back(vector_store: Chroma):
    """
    Step-Back: Generalize query → Retrieve broader context → Answer specific.

    Original: "Is Qdrant better than FAISS for production RAG with 10M vectors?"
    Step-back: "What are the key differences between vector databases for production use?"
    → Retrieve general comparison docs
    → Answer the specific question with broader context
    """
    print("\n" + "=" * 70)
    print("⬅️ STEP-BACK PROMPTING")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    specific_question = "Which embedding model should I use for multilingual RAG with 50+ languages?"
    print(f"\n❓ Specific Query: {specific_question}")

    # --- Step 1: Generate step-back question ---
    stepback_prompt = ChatPromptTemplate.from_template(
        """Given this specific question, generate a broader, more general
        question that would help provide context for answering the original.

        Specific question: {question}
        General step-back question:"""
    )

    stepback_question = (stepback_prompt | llm | StrOutputParser()).invoke({
        "question": specific_question
    })
    print(f"   ⬅️ Step-back: {stepback_question}")

    # --- Step 2: Retrieve for BOTH questions ---
    specific_docs = retriever.invoke(specific_question)
    stepback_docs = retriever.invoke(stepback_question)

    # Combine and deduplicate
    all_docs = specific_docs + stepback_docs
    seen = set()
    unique_docs = []
    for doc in all_docs:
        key = doc.page_content[:100]
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    print(f"\n   📚 Specific retrieval: {len(specific_docs)} docs")
    print(f"   📚 Step-back retrieval: {len(stepback_docs)} docs")
    print(f"   📚 Combined (deduped): {len(unique_docs)} docs")

    # --- Step 3: Generate answer with broader context ---
    context = "\n\n".join([d.page_content for d in unique_docs])
    answer_prompt = ChatPromptTemplate.from_template(
        """Use the following broad context to answer a specific question.
        First consider the general principles, then apply them to the specific case.

        Context: {context}
        Question: {question}
        Answer:"""
    )

    answer = (answer_prompt | llm | StrOutputParser()).invoke({
        "context": context, "question": specific_question,
    })
    print(f"\n   💡 Answer: {answer[:300]}...")


# ============================================================================
# PATTERN 4: SPECULATIVE RAG
# ============================================================================
# Problem: Full RAG pipeline is slow (retrieve + LLM call = 2-5 seconds).
#
# Solution: Use a small, fast model to DRAFT an answer.
#           Use a large, accurate model to VERIFY/refine.
#           If draft is good → return immediately (save time).
#           If draft is bad → full retrieval + regeneration.
#
# Paper: "Speculative RAG" (Google Research, 2024)
# ============================================================================


def demo_speculative_rag(vector_store: Chroma):
    """
    Speculative RAG: Small model drafts → Large model verifies.

    Benefits:
    - 40-60% faster for simple queries (draft accepted without full retrieval)
    - Same quality for complex queries (full pipeline used as fallback)
    - Cost savings: small model calls are cheap
    """
    print("\n" + "=" * 70)
    print("⚡ SPECULATIVE RAG")
    print("=" * 70)

    # Small model for drafting (fast, cheap)
    drafter = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # Large model for verification (slow, expensive, accurate)
    verifier = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # In real production: drafter=gpt-4o-mini, verifier=gpt-4o or claude-sonnet

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    question = "What is the purpose of reranking in RAG?"
    print(f"\n❓ Query: {question}")

    # --- Step 1: Quick retrieval (fewer docs, faster) ---
    quick_docs = vector_store.similarity_search(question, k=2)
    quick_context = "\n\n".join([d.page_content for d in quick_docs])

    # --- Step 2: Draft answer with small model ---
    draft_prompt = ChatPromptTemplate.from_template(
        "Answer concisely:\nContext: {context}\nQuestion: {question}\nAnswer:"
    )
    draft = (draft_prompt | drafter | StrOutputParser()).invoke({
        "context": quick_context, "question": question,
    })
    print(f"\n   📝 Draft (fast model): {draft[:200]}...")

    # --- Step 3: Verify with large model ---
    verify_prompt = ChatPromptTemplate.from_template(
        """Evaluate this draft answer for accuracy and completeness.
        
        Question: {question}
        Context: {context}
        Draft answer: {draft}

        Is this draft:
        A) GOOD - Accurate and complete enough to return as-is
        B) NEEDS_IMPROVEMENT - Contains errors or missing key information

        Respond with just A or B, then explain briefly:"""
    )

    verification = (verify_prompt | verifier | StrOutputParser()).invoke({
        "question": question, "context": quick_context, "draft": draft,
    })
    print(f"\n   🔍 Verification: {verification[:200]}...")

    if "A" in verification[:5] or "GOOD" in verification.upper()[:20]:
        print("\n   ✅ Draft ACCEPTED — returning fast answer (saved ~1-2s)")
        final_answer = draft
    else:
        print("\n   ⚠️ Draft REJECTED — running full retrieval pipeline...")
        # Full retrieval with more docs
        full_docs = retriever.invoke(question)
        full_context = "\n\n".join([d.page_content for d in full_docs])
        final_answer = (draft_prompt | verifier | StrOutputParser()).invoke({
            "context": full_context, "question": question,
        })
        print(f"   💡 Full answer: {final_answer[:200]}...")


# ============================================================================
# RUN
# ============================================================================


def run_advanced_patterns():
    """Complete advanced patterns module."""
    print("\n" + "=" * 70)
    print("🚀 MODULE 8: ADVANCED RAG PATTERNS")
    print("=" * 70)

    vector_store, chunks = setup_chroma()

    demo_raptor(vector_store, chunks)
    demo_flare(vector_store)
    demo_step_back(vector_store)
    demo_speculative_rag(vector_store)

    print("\n" + "=" * 70)
    print("✅ ADVANCED PATTERNS COMPLETE!")
    print("=" * 70)
    print("""
    📋 Pattern Summary:
    ┌──────────────────┬────────────────────────────┬────────────────────────┐
    │ Pattern          │ What it Solves              │ When to Use            │
    ├──────────────────┼────────────────────────────┼────────────────────────┤
    │ RAPTOR           │ Multi-level abstraction     │ Long docs, summary Qs  │
    │ FLARE            │ Mid-generation uncertainty  │ Long-form generation   │
    │ Step-Back        │ Too-specific queries        │ Niche/narrow questions │
    │ Speculative RAG  │ Latency optimization        │ High-traffic systems   │
    └──────────────────┴────────────────────────────┴────────────────────────┘

    💡 ALL patterns are vector-DB agnostic.
       The intelligence is in the PIPELINE DESIGN, not the database.
    """)


if __name__ == "__main__":
    run_advanced_patterns()
