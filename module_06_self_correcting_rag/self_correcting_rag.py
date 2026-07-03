"""
============================================================================
MODULE 6: SELF-CORRECTING RAG — CRAG + SELF-RAG + ADAPTIVE RAG
============================================================================
Normal RAG blindly trusts whatever it retrieves. Self-Correcting RAG
EVALUATES retrieval quality and takes corrective action if needed.

🔥 THREE PATTERNS:

1. CORRECTIVE RAG (CRAG):
   Retrieve → Evaluate quality → If bad → Web search fallback → Generate

2. SELF-RAG:
   Retrieve → Generate → Self-critique → If unsupported → Re-retrieve → Regenerate

3. ADAPTIVE RAG:
   Analyze query → Route to best strategy:
   - Simple → Naive RAG
   - Complex → Multi-step with reranking
   - Ambiguous → Web search + RAG fusion

🏢 ENTERPRISE REALITY CHECK:
    - Self-Correcting RAG is 100% vector-DB agnostic
    - The intelligence is in the LLM routing/evaluation, not the DB
    - Adds 1-3 extra LLM calls per query (latency trade-off)
    - Used at Google, Microsoft, Anthropic for high-stakes QA
============================================================================
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

load_dotenv()


def setup_chroma(docs_dir: str = None) -> Chroma:
    """Shared Chroma setup for all self-correcting RAG patterns."""
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")

    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks, embedding=embeddings,
        collection_name="self_correcting_rag",
    )
    print(f"✅ Chroma ready: {len(chunks)} chunks indexed")
    return vector_store


# ============================================================================
# PATTERN 1: CORRECTIVE RAG (CRAG)
# ============================================================================
# Flow:
#   1. Retrieve from Chroma
#   2. LLM evaluates: Are these docs RELEVANT to the query?
#   3. If YES → Generate answer from retrieved docs
#   4. If NO  → Fallback to web search → Generate from web results
#   5. If AMBIGUOUS → Combine both and generate
#
# This is the paper by Yan et al. (2024): "Corrective Retrieval Augmented Generation"
# ============================================================================


def demo_corrective_rag(vector_store: Chroma):
    """
    CRAG: Evaluate retrieval quality → Fallback if needed.

    Real production example:
    Query: "What's the latest iPhone price?"
    → Chroma retrieves: docs about AI engineering (IRRELEVANT!)
    → Grader says: "NOT RELEVANT"
    → Fallback: Web search for iPhone price
    → Generate from web results

    Query: "What is RAG?"
    → Chroma retrieves: docs explaining RAG (RELEVANT!)
    → Grader says: "RELEVANT"
    → Generate from retrieved docs
    """
    print("\n" + "=" * 70)
    print("🔧 CORRECTIVE RAG (CRAG)")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # --- Step 1: Retrieval Quality Grader ---
    grader_prompt = ChatPromptTemplate.from_template(
        """You are a grader assessing whether a retrieved document is relevant
        to the user question. Give a binary score 'yes' or 'no'.
        
        Retrieved document: {document}
        User question: {question}
        
        Is this document relevant to answering the question?
        Respond with ONLY 'yes' or 'no':"""
    )
    grader_chain = grader_prompt | llm | StrOutputParser()

    # --- Step 2: Web Search Fallback (simulated) ---
    def web_search_fallback(query: str) -> list[Document]:
        """
        Production mein yahan Tavily/SerpAPI/Google Search API use karoge.
        Abhi simulate kar rahe hain.
        """
        print(f"   🌐 Web search fallback triggered for: {query}")
        return [
            Document(
                page_content=f"[Web Result] Based on latest information about '{query}': "
                f"This information was not found in the knowledge base and was "
                f"retrieved from the web.",
                metadata={"source": "web_search"},
            )
        ]

    # --- Step 3: Run CRAG Pipeline ---
    test_queries = [
        "What is RAG and how does it work?",      # Should be RELEVANT (in our docs)
        "What is the latest iPhone 16 price?",      # Should be NOT RELEVANT (not in docs)
    ]

    for question in test_queries:
        print(f"\n❓ Query: {question}")

        # Retrieve
        docs = retriever.invoke(question)
        print(f"   📚 Retrieved {len(docs)} chunks from Chroma")

        # Grade each document
        relevant_docs = []
        irrelevant_count = 0

        for doc in docs:
            grade = grader_chain.invoke({
                "document": doc.page_content[:500],
                "question": question,
            }).strip().lower()

            if grade == "yes":
                relevant_docs.append(doc)
                print(f"   ✅ RELEVANT: {doc.page_content[:80]}...")
            else:
                irrelevant_count += 1
                print(f"   ❌ NOT RELEVANT: {doc.page_content[:80]}...")

        # Decide: use retrieved docs or fallback
        if len(relevant_docs) >= 2:
            print(f"\n   📊 Decision: USE RETRIEVED DOCS ({len(relevant_docs)} relevant)")
            context_docs = relevant_docs
        else:
            print(f"\n   📊 Decision: FALLBACK TO WEB SEARCH (only {len(relevant_docs)} relevant)")
            web_docs = web_search_fallback(question)
            context_docs = relevant_docs + web_docs

        # Generate answer
        context = "\n\n".join([d.page_content for d in context_docs])
        answer_prompt = ChatPromptTemplate.from_template(
            "Answer based on this context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "context": context, "question": question
        })
        print(f"\n   💡 Answer: {answer[:200]}...")


# ============================================================================
# PATTERN 2: SELF-RAG
# ============================================================================
# Flow:
#   1. Retrieve from Chroma
#   2. Generate initial answer
#   3. Self-critique: Is the answer SUPPORTED by the retrieved docs?
#   4. If YES → Return answer
#   5. If NO  → Generate new search query → Re-retrieve → Regenerate
#
# Key insight: The LLM critiques its OWN output, not just the retrieval.
# ============================================================================


def demo_self_rag(vector_store: Chroma):
    """
    Self-RAG: Generate → Self-critique → Re-retrieve if needed.

    This catches HALLUCINATIONS:
    - LLM might generate confident but wrong answers
    - Self-critique step checks: "Is my answer actually supported?"
    - If not → re-retrieve with refined query → regenerate
    """
    print("\n" + "=" * 70)
    print("🪞 SELF-RAG (Self-Reflective RAG)")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    question = "What embedding models are recommended and what are their dimensions?"
    print(f"\n❓ Query: {question}")

    # --- Step 1: Retrieve ---
    docs = retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    print(f"   📚 Retrieved {len(docs)} chunks")

    # --- Step 2: Generate initial answer ---
    gen_prompt = ChatPromptTemplate.from_template(
        "Answer based on this context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    initial_answer = (gen_prompt | llm | StrOutputParser()).invoke({
        "context": context, "question": question,
    })
    print(f"\n   📝 Initial answer: {initial_answer[:200]}...")

    # --- Step 3: Self-critique ---
    critique_prompt = ChatPromptTemplate.from_template(
        """Evaluate whether the following answer is fully supported by the
        provided context. Check for:
        1. Are all claims in the answer backed by the context?
        2. Are there any hallucinated facts not in the context?
        3. Is anything important missing?

        Context: {context}
        Answer: {answer}

        Respond with:
        - "SUPPORTED" if the answer is fully grounded in context
        - "PARTIALLY_SUPPORTED" if some claims lack evidence
        - "NOT_SUPPORTED" if the answer contains hallucinations

        Also explain briefly why.

        Evaluation:"""
    )

    critique = (critique_prompt | llm | StrOutputParser()).invoke({
        "context": context, "answer": initial_answer,
    })
    print(f"\n   🔍 Self-Critique: {critique[:200]}...")

    # --- Step 4: If not supported → refine and re-retrieve ---
    if "NOT_SUPPORTED" in critique.upper() or "PARTIALLY" in critique.upper():
        print("\n   ⚠️ Answer not fully supported — refining query...")

        # Generate refined search query
        refine_prompt = ChatPromptTemplate.from_template(
            """The previous answer to "{question}" was not fully supported.
            Generate a better, more specific search query to find the missing information.
            
            Refined search query:"""
        )
        refined_query = (refine_prompt | llm | StrOutputParser()).invoke({
            "question": question
        })
        print(f"   🔄 Refined query: {refined_query}")

        # Re-retrieve with refined query
        new_docs = retriever.invoke(refined_query)
        new_context = context + "\n\n" + "\n\n".join([d.page_content for d in new_docs])

        # Regenerate
        final_answer = (gen_prompt | llm | StrOutputParser()).invoke({
            "context": new_context, "question": question,
        })
        print(f"\n   💡 Refined answer: {final_answer[:200]}...")
    else:
        print("\n   ✅ Answer is fully supported! No refinement needed.")
        final_answer = initial_answer


# ============================================================================
# PATTERN 3: ADAPTIVE RAG
# ============================================================================
# Flow:
#   1. Analyze query complexity
#   2. Route to best strategy:
#      - SIMPLE → Direct Naive RAG (fast)
#      - COMPLEX → Multi-step retrieval + reranking (thorough)
#      - OUT_OF_SCOPE → Web search (external knowledge needed)
#
# This is the "router" pattern — the LLM decides HOW to answer.
# ============================================================================


def demo_adaptive_rag(vector_store: Chroma):
    """
    Adaptive RAG: Route queries to the best retrieval strategy.

    Simple queries don't need complex pipelines (waste of time/money).
    Complex queries need multi-step retrieval.
    Out-of-scope queries need web search.
    """
    print("\n" + "=" * 70)
    print("🧠 ADAPTIVE RAG (Query Router)")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # --- Router: Classify query complexity ---
    router_prompt = ChatPromptTemplate.from_template(
        """Classify this query into one of three categories:

        1. SIMPLE - Can be answered with a straightforward fact lookup
        2. COMPLEX - Requires synthesizing information from multiple sources
        3. OUT_OF_SCOPE - Cannot be answered from an AI engineering knowledge base

        Query: {question}

        Respond with ONLY one word: SIMPLE, COMPLEX, or OUT_OF_SCOPE"""
    )
    router_chain = router_prompt | llm | StrOutputParser()

    # --- Strategy implementations ---
    def simple_rag(question: str) -> str:
        """Fast path: direct retrieval + generation."""
        docs = retriever.invoke(question)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = ChatPromptTemplate.from_template(
            "Answer concisely:\nContext: {context}\nQuestion: {question}\nAnswer:"
        )
        return (prompt | llm | StrOutputParser()).invoke({
            "context": context, "question": question
        })

    def complex_rag(question: str) -> str:
        """Thorough path: multi-query + synthesis."""
        # Decompose into sub-questions
        decompose_prompt = ChatPromptTemplate.from_template(
            """Break this complex question into 2-3 simpler sub-questions
            that can be answered independently:

            Question: {question}

            Sub-questions (one per line):"""
        )
        sub_qs = (decompose_prompt | llm | StrOutputParser()).invoke({"question": question})
        sub_questions = [q.strip().lstrip("0123456789.-) ") for q in sub_qs.split("\n") if q.strip()]

        print(f"   📝 Decomposed into {len(sub_questions)} sub-questions:")
        for sq in sub_questions:
            print(f"      → {sq}")

        # Retrieve for each sub-question
        all_docs = []
        for sq in sub_questions[:3]:
            docs = retriever.invoke(sq)
            all_docs.extend(docs)

        # Deduplicate
        seen = set()
        unique_docs = []
        for doc in all_docs:
            if doc.page_content[:100] not in seen:
                seen.add(doc.page_content[:100])
                unique_docs.append(doc)

        context = "\n\n".join([d.page_content for d in unique_docs[:8]])
        prompt = ChatPromptTemplate.from_template(
            "Synthesize a thorough answer:\nContext: {context}\nQuestion: {question}\nAnswer:"
        )
        return (prompt | llm | StrOutputParser()).invoke({
            "context": context, "question": question
        })

    def out_of_scope_handler(question: str) -> str:
        """Web search fallback for out-of-scope queries."""
        return f"This question is outside the knowledge base scope. In production, this would trigger a web search for: '{question}'"

    # --- Test routing ---
    test_queries = [
        ("What is RAG?", "SIMPLE"),
        ("Compare all chunking strategies and explain which is best for legal documents", "COMPLEX"),
        ("What's the weather in Tokyo today?", "OUT_OF_SCOPE"),
    ]

    for question, expected in test_queries:
        route = router_chain.invoke({"question": question}).strip().upper()
        print(f"\n❓ Query: {question}")
        print(f"   🛣️ Route: {route} (expected: {expected})")

        if "SIMPLE" in route:
            answer = simple_rag(question)
        elif "COMPLEX" in route:
            answer = complex_rag(question)
        else:
            answer = out_of_scope_handler(question)

        print(f"   💡 Answer: {answer[:200]}...")


# ============================================================================
# RUN
# ============================================================================


def run_self_correcting_rag():
    """Complete self-correcting RAG module."""
    print("\n" + "=" * 70)
    print("🚀 MODULE 6: SELF-CORRECTING RAG")
    print("=" * 70)

    vector_store = setup_chroma()

    demo_corrective_rag(vector_store)
    demo_self_rag(vector_store)
    demo_adaptive_rag(vector_store)

    print("\n" + "=" * 70)
    print("✅ SELF-CORRECTING RAG COMPLETE!")
    print("=" * 70)
    print("""
    📋 Pattern Summary:
    ┌──────────────────┬──────────────────────────┬────────────────────────┐
    │ Pattern          │ What it fixes            │ Extra LLM calls        │
    ├──────────────────┼──────────────────────────┼────────────────────────┤
    │ Corrective RAG   │ Irrelevant retrieval     │ +1 (grader)            │
    │ Self-RAG         │ Hallucinated answers     │ +1-2 (critique+refine) │
    │ Adaptive RAG     │ One-size-fits-all        │ +1 (router)            │
    └──────────────────┴──────────────────────────┴────────────────────────┘

    💡 ALL of these are vector-DB agnostic.
       Swap Chroma → Qdrant → Pinecone — same patterns work.
    """)


if __name__ == "__main__":
    run_self_correcting_rag()
