"""
============================================================================
MODULE 3: CHUNKING STRATEGIES & EMBEDDINGS
============================================================================
Garbage in, garbage out. If your chunks are bad, your retrieval is bad.

🔥 CHUNKING STRATEGIES:
1. Fixed-Size Chunking (Character split) - Dumb but fast.
2. Recursive Character Split - Smart, respects paragraphs/sentences. (Industry Standard)
3. Semantic Chunking - Breaks based on meaning shift using embeddings. (Advanced)
4. Agentic Chunking (Propositional) - LLM rewrites text into standalone facts. (Best quality, high cost)

🏢 ENTERPRISE REALITY CHECK:
    - Chroma/Qdrant/Pinecone DO NOT care how you chunk. They just store vectors.
    - RecursiveCharacterTextSplitter is used in 90% of production systems.
    - Semantic Chunking is great for unstructured docs (PDFs).
============================================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.document_loaders import TextLoader

load_dotenv()


def demo_chunking_strategies():
    """Different chunking strategies demonstrate karta hai."""
    print("\n" + "=" * 70)
    print("✂️ MODULE 3: CHUNKING STRATEGIES")
    print("=" * 70)

    # Sample text with clear structure
    text = (
        "RAG (Retrieval-Augmented Generation) is powerful. It grounds LLMs in facts.\n\n"
        "However, chunking is hard. If you cut a sentence in half, meaning is lost. "
        "Therefore, we use overlap to preserve context.\n\n"
        "Advanced techniques include Semantic Chunking. This uses embeddings to find where "
        "the topic actually shifts, rather than just looking for newline characters."
    )
    print(f"📄 Original Text length: {len(text)} chars\n")

    # --- 1. Character Splitter (Dumb) ---
    print("📌 1. CharacterTextSplitter (Fixed size, cuts anywhere)")
    char_splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=50,
        chunk_overlap=10
    )
    docs = char_splitter.create_documents([text])
    for i, d in enumerate(docs):
        print(f"   [{i}] {d.page_content}")

    # --- 2. Recursive Character Splitter (Smart/Standard) ---
    print("\n📌 2. RecursiveCharacterTextSplitter (Respects paragraphs/sentences)")
    rec_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", ". ", " "]
    )
    docs = rec_splitter.create_documents([text])
    for i, d in enumerate(docs):
        print(f"   [{i}] {d.page_content}")

    # --- 3. Semantic Chunker (Advanced) ---
    print("\n📌 3. Semantic Chunker (Splits when meaning changes)")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    try:
        semantic_splitter = SemanticChunker(
            embeddings, breakpoint_threshold_type="percentile"
        )
        docs = semantic_splitter.create_documents([text])
        for i, d in enumerate(docs):
            print(f"   [{i}] {d.page_content}")
    except Exception as e:
        print(f"   ⚠️ SemanticChunker error (often needs specific package versions): {e}")

    print("\n💡 Conclusion: Use RecursiveCharacterTextSplitter by default.")
    print("   Set chunk_size=500-1000 and overlap=10-20% for optimal RAG.")


if __name__ == "__main__":
    demo_chunking_strategies()
