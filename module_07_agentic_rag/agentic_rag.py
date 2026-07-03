"""
============================================================================
MODULE 7: AGENTIC RAG — LLM AS THE ORCHESTRATOR
============================================================================
Normal RAG: Question → Retrieve → Generate (fixed flow)
Agentic RAG: Question → Agent DECIDES what to do → Tools → Answer

🔥 PATTERNS:
1. TOOL-CALLING RAG: LLM decides which tools to invoke
2. MULTI-STEP REASONING: Decompose → Retrieve per step → Synthesize
3. LANGGRAPH STATE MACHINE: Graph-based agent with state management

🏢 ENTERPRISE NOTE: Agentic RAG is 100% vector-DB agnostic.
   The agent layer is independent of storage.
============================================================================
"""

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_core.documents import Document

load_dotenv()


def setup_chroma(docs_dir: str = None) -> Chroma:
    if docs_dir is None:
        docs_dir = str(Path(__file__).parent.parent / "data" / "sample_docs")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, collection_name="agentic_rag",
    )
    print(f"✅ Chroma ready: {len(chunks)} chunks")
    return vector_store


# ============================================================================
# PATTERN 1: TOOL-CALLING RAG
# ============================================================================

def demo_tool_calling_rag(vector_store: Chroma):
    """LLM decides which tools to use for each query."""
    print("\n" + "=" * 70)
    print("🛠️ TOOL-CALLING RAG")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    @tool
    def vector_search(query: str) -> str:
        """Search the AI Engineering knowledge base."""
        docs = vector_store.similarity_search(query, k=3)
        if not docs:
            return "No relevant documents found."
        return "\n\n".join([f"[Doc {i+1}] {d.page_content}" for i, d in enumerate(docs)])

    @tool
    def web_search(query: str) -> str:
        """Search the web for current info not in knowledge base."""
        return f"[Simulated Web Result] Latest info about '{query}'"

    @tool
    def calculator(expression: str) -> str:
        """Calculate a math expression."""
        try:
            return f"Result: {eval(expression, {'__builtins__': {}})}"
        except Exception as e:
            return f"Error: {e}"

    llm_with_tools = llm.bind_tools([vector_search, web_search, calculator])

    for query in ["What chunking strategies are used in RAG?", "What is 1536 * 0.0004?"]:
        print(f"\n❓ Query: {query}")
        response = llm_with_tools.invoke(query)
        if response.tool_calls:
            for tc in response.tool_calls:
                print(f"   🛠️ Tool: {tc['name']} | Args: {tc['args']}")
                tool_map = {"vector_search": vector_search, "web_search": web_search, "calculator": calculator}
                result = tool_map[tc['name']].invoke(tc['args'])
                print(f"   📤 Result: {str(result)[:150]}...")
        else:
            print(f"   💬 Direct: {response.content[:150]}...")


# ============================================================================
# PATTERN 2: MULTI-STEP REASONING
# ============================================================================

def demo_multi_step_reasoning(vector_store: Chroma):
    """Decompose complex questions → retrieve per step → synthesize."""
    print("\n" + "=" * 70)
    print("🧩 MULTI-STEP REASONING RAG")
    print("=" * 70)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    question = "Compare vector databases and recommend the best for production RAG"
    print(f"\n❓ Query: {question}")

    # Decompose
    decompose_prompt = ChatPromptTemplate.from_template(
        "Break this into 3 sub-questions:\nQuestion: {question}\nSub-questions:"
    )
    sub_qs = (decompose_prompt | llm | StrOutputParser()).invoke({"question": question})
    sub_questions = [q.strip().lstrip("0123456789.-) ") for q in sub_qs.split("\n") if q.strip()]

    # Retrieve + answer each
    findings = []
    for i, sq in enumerate(sub_questions[:3], 1):
        docs = retriever.invoke(sq)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = ChatPromptTemplate.from_template(
            "Answer:\nContext: {context}\nQuestion: {question}\nAnswer:")
        answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": sq})
        findings.append(f"Step {i}: {answer}")
        print(f"   Step {i}: {sq[:60]}...")
        print(f"   → {answer[:100]}...")

    # Synthesize
    synth_prompt = ChatPromptTemplate.from_template(
        "Synthesize:\nFindings: {findings}\nQuestion: {question}\nAnswer:")
    final = (synth_prompt | llm | StrOutputParser()).invoke({
        "findings": "\n\n".join(findings), "question": question})
    print(f"\n   🎯 FINAL: {final[:200]}...")


# ============================================================================
# PATTERN 3: LANGGRAPH AGENT
# ============================================================================

def demo_langgraph_rag(vector_store: Chroma):
    """LangGraph state machine: Retrieve → Grade → Generate/WebSearch."""
    print("\n" + "=" * 70)
    print("📊 LANGGRAPH AGENTIC RAG")
    print("=" * 70)

    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        print("   ⚠️ LangGraph not installed. pip install langgraph")
        return

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    class AgentState(TypedDict):
        question: str
        documents: list[Document]
        generation: str
        web_search_needed: bool

    def retrieve_node(state):
        docs = retriever.invoke(state["question"])
        print("   📚 Retrieved docs")
        return {"documents": docs}

    def grade_node(state):
        prompt = ChatPromptTemplate.from_template(
            "Are these docs relevant?\nDocs: {docs}\nQ: {q}\nAnswer yes/no:")
        text = "\n".join([d.page_content[:150] for d in state["documents"]])
        grade = (prompt | llm | StrOutputParser()).invoke({"docs": text, "q": state["question"]})
        need_web = "yes" not in grade.lower()
        print(f"   📊 Grade: {'NOT relevant' if need_web else 'RELEVANT'}")
        return {"web_search_needed": need_web}

    def generate_node(state):
        context = "\n\n".join([d.page_content for d in state["documents"]])
        prompt = ChatPromptTemplate.from_template(
            "Answer:\nContext: {context}\nQ: {q}\nAnswer:")
        answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "q": state["question"]})
        return {"generation": answer}

    def web_search_node(state):
        print("   🌐 Web search fallback")
        web_doc = Document(page_content=f"[Web] Result for: {state['question']}", metadata={"source": "web"})
        return {"documents": state["documents"] + [web_doc]}

    def should_web_search(state):
        return "web_search" if state.get("web_search_needed", False) else "generate"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)
    graph.add_node("web_search", web_search_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", should_web_search, {"generate": "generate", "web_search": "web_search"})
    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", END)
    app = graph.compile()

    for q in ["What is chunking in RAG?", "What's the latest iPhone price?"]:
        print(f"\n   ❓ Query: {q}")
        result = app.invoke({"question": q, "documents": [], "generation": "", "web_search_needed": False})
        print(f"   💡 {result['generation'][:150]}...")


def run_agentic_rag():
    print("\n🚀 MODULE 7: AGENTIC RAG\n" + "=" * 70)
    vs = setup_chroma()
    demo_tool_calling_rag(vs)
    demo_multi_step_reasoning(vs)
    demo_langgraph_rag(vs)
    print("\n✅ AGENTIC RAG COMPLETE!")


if __name__ == "__main__":
    run_agentic_rag()
