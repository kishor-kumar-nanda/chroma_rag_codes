"""
============================================================================
MODULE 9: RAG EVALUATION — MEASURING QUALITY WITH RAGAS
============================================================================
"Agar measure nahi kar sakta, toh improve kaise karega?" — Lord Kelvin (probably)

🔥 WHAT WE MEASURE:
1. Faithfulness — Is the answer grounded in retrieved context? (no hallucination)
2. Answer Relevancy — Does the answer actually address the question?
3. Context Precision — Are the retrieved chunks relevant? (signal vs noise)
4. Context Recall — Did we retrieve ALL the relevant chunks?

🏢 ENTERPRISE NOTE:
    - RAGAS is the industry standard for RAG evaluation
    - Works with ANY vector DB (evaluation is pipeline-level, not DB-level)
    - Run eval after ANY pipeline change (embedding model, chunk size, etc.)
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

load_dotenv()


def setup_eval_pipeline(docs_dir: str = None):
    """Setup complete RAG pipeline for evaluation."""
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")

    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, collection_name="eval_rag",
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    print(f"✅ Eval pipeline ready: {len(chunks)} chunks")
    return vector_store, retriever, llm, chunks


# ============================================================================
# CUSTOM EVALUATION (No RAGAS dependency — pure LLM-as-judge)
# ============================================================================

def evaluate_faithfulness(question: str, answer: str, context: str, llm) -> dict:
    """
    Faithfulness: Is the answer grounded in the context?
    Score 0-1: 1 = fully grounded, 0 = complete hallucination
    """
    prompt = ChatPromptTemplate.from_template(
        """Evaluate whether the answer is FULLY supported by the context.
        
        Context: {context}
        Question: {question}
        Answer: {answer}
        
        For each claim in the answer, check if it's in the context.
        Score (0.0 to 1.0): 1.0 = all claims supported, 0.0 = no claims supported.
        
        Respond with ONLY a number between 0.0 and 1.0:"""
    )
    score = (prompt | llm | StrOutputParser()).invoke({
        "context": context, "question": question, "answer": answer
    })
    try:
        return {"faithfulness": float(score.strip())}
    except ValueError:
        return {"faithfulness": 0.5}


def evaluate_relevancy(question: str, answer: str, llm) -> dict:
    """
    Answer Relevancy: Does the answer actually address the question?
    """
    prompt = ChatPromptTemplate.from_template(
        """Rate how well this answer addresses the question.
        
        Question: {question}
        Answer: {answer}
        
        Score (0.0 to 1.0): 1.0 = perfectly relevant, 0.0 = completely irrelevant.
        Respond with ONLY a number:"""
    )
    score = (prompt | llm | StrOutputParser()).invoke({"question": question, "answer": answer})
    try:
        return {"relevancy": float(score.strip())}
    except ValueError:
        return {"relevancy": 0.5}


def evaluate_context_precision(question: str, contexts: list, llm) -> dict:
    """
    Context Precision: How many retrieved chunks are actually relevant?
    High precision = no noise in retrieved docs.
    """
    prompt = ChatPromptTemplate.from_template(
        """For each retrieved chunk, assess if it's relevant to the question.
        
        Question: {question}
        
        Chunks:
        {chunks}
        
        How many of these chunks are relevant (as a ratio 0.0 to 1.0)?
        Respond with ONLY a number:"""
    )
    chunks_text = "\n\n".join([f"[{i+1}] {c[:200]}" for i, c in enumerate(contexts)])
    score = (prompt | llm | StrOutputParser()).invoke({
        "question": question, "chunks": chunks_text
    })
    try:
        return {"context_precision": float(score.strip())}
    except ValueError:
        return {"context_precision": 0.5}


def run_full_evaluation():
    """Complete evaluation pipeline with test dataset."""
    print("\n" + "=" * 70)
    print("🚀 MODULE 9: RAG EVALUATION")
    print("=" * 70)

    vector_store, retriever, llm, chunks = setup_eval_pipeline()

    # Test dataset (question + expected key info)
    test_set = [
        {"question": "What is RAG?", "key_info": "retrieval augmented generation"},
        {"question": "What chunking strategies exist?", "key_info": "fixed, recursive, semantic"},
        {"question": "What is the capital of Mars?", "key_info": "should say unknown"},
    ]

    prompt = ChatPromptTemplate.from_template(
        "Answer from context only:\nContext: {context}\nQuestion: {question}\nAnswer:"
    )

    results = []
    for tc in test_set:
        q = tc["question"]
        docs = retriever.invoke(q)
        context = "\n\n".join([d.page_content for d in docs])
        answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": q})

        # Evaluate
        faith = evaluate_faithfulness(q, answer, context, llm)
        rel = evaluate_relevancy(q, answer, llm)
        prec = evaluate_context_precision(q, [d.page_content for d in docs], llm)

        result = {"question": q, "answer": answer[:100], **faith, **rel, **prec}
        results.append(result)

        print(f"\n❓ {q}")
        print(f"   💡 Answer: {answer[:100]}...")
        print(f"   📊 Faithfulness: {faith['faithfulness']:.2f}")
        print(f"   📊 Relevancy: {rel['relevancy']:.2f}")
        print(f"   📊 Context Precision: {prec['context_precision']:.2f}")

    # Summary
    avg_faith = sum(r["faithfulness"] for r in results) / len(results)
    avg_rel = sum(r["relevancy"] for r in results) / len(results)
    avg_prec = sum(r["context_precision"] for r in results) / len(results)

    print(f"\n{'='*70}")
    print(f"📊 EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"   Avg Faithfulness:      {avg_faith:.2f}")
    print(f"   Avg Relevancy:         {avg_rel:.2f}")
    print(f"   Avg Context Precision: {avg_prec:.2f}")
    print(f"   Overall Score:         {(avg_faith + avg_rel + avg_prec) / 3:.2f}")


if __name__ == "__main__":
    run_full_evaluation()
