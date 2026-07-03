"""
============================================================================
MODULE 1B: CHROMADB METADATA FILTERING — ADVANCED WHERE CLAUSES
============================================================================
Enterprise RAG mein filtering = 70% of the battle.
Agar filter galat lagaya → irrelevant docs aayenge → hallucination guarantee.

🏢 ENTERPRISE REALITY CHECK:
    - Chroma: Post-filtering (search first, then filter results)
    - Qdrant: Pre-filtering (filter first, then search within filtered set)
    - At 10M+ vectors, pre-filtering is 3-5x faster
    - For <1M vectors, difference is negligible

This module covers ALL Chroma filter operators with real examples.
============================================================================
"""

import chromadb


def setup_demo_collection():
    """
    Demo data setup — HR documents collection for a company.
    """
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="company_docs",
        metadata={"hnsw:space": "cosine"},
    )

    # Add diverse company documents with rich metadata
    collection.add(
        documents=[
            "Annual leave policy: All employees get 24 days of paid leave per year.",
            "Remote work policy: Engineering teams can work remotely 3 days per week.",
            "Performance review process: Conducted quarterly with 360-degree feedback.",
            "Parental leave: 6 months maternity, 4 weeks paternity leave available.",
            "Travel reimbursement: Business travel expenses reimbursed within 30 days.",
            "Stock options vesting: 4-year vesting schedule with 1-year cliff.",
            "Health insurance: Premium plan covers family. Dental and vision included.",
            "Code of conduct: Zero tolerance for harassment. Anonymous reporting available.",
            "Onboarding checklist: IT setup, buddy assignment, 30-60-90 day plan.",
            "Salary revision policy: Annual revisions in April based on performance rating.",
        ],
        metadatas=[
            {"department": "hr", "category": "leave", "year": 2025, "priority": "medium", "applicable_to": "all"},
            {"department": "hr", "category": "work_arrangement", "year": 2025, "priority": "high", "applicable_to": "engineering"},
            {"department": "hr", "category": "performance", "year": 2025, "priority": "high", "applicable_to": "all"},
            {"department": "hr", "category": "leave", "year": 2025, "priority": "high", "applicable_to": "all"},
            {"department": "finance", "category": "reimbursement", "year": 2024, "priority": "medium", "applicable_to": "all"},
            {"department": "finance", "category": "compensation", "year": 2024, "priority": "high", "applicable_to": "all"},
            {"department": "hr", "category": "benefits", "year": 2025, "priority": "high", "applicable_to": "all"},
            {"department": "legal", "category": "compliance", "year": 2025, "priority": "critical", "applicable_to": "all"},
            {"department": "hr", "category": "onboarding", "year": 2025, "priority": "medium", "applicable_to": "new_hires"},
            {"department": "hr", "category": "compensation", "year": 2025, "priority": "high", "applicable_to": "all"},
        ],
        ids=[f"doc_{i}" for i in range(1, 11)],
    )

    print(f"✅ Setup complete: {collection.count()} documents in 'company_docs'")
    return client, collection


# ============================================================================
# OPERATOR 1: $eq (Equals) — Most common
# ============================================================================


def demo_eq_filter(collection):
    """
    $eq = exact match. Default operator when you just pass a dict.
    {"department": "hr"} is shorthand for {"department": {"$eq": "hr"}}
    """
    print("\n" + "=" * 60)
    print("📌 $eq (Equals)")

    # These two are identical:
    # Shorthand:
    results_short = collection.query(
        query_texts=["leave policy"],
        n_results=3,
        where={"department": "hr"},
    )

    # Explicit:
    results_explicit = collection.query(
        query_texts=["leave policy"],
        n_results=3,
        where={"department": {"$eq": "hr"}},
    )

    print(f"   Shorthand found: {len(results_short['documents'][0])} docs")
    print(f"   Explicit found:  {len(results_explicit['documents'][0])} docs")
    for doc in results_short["documents"][0]:
        print(f"   → {doc[:80]}...")


# ============================================================================
# OPERATOR 2: $ne (Not Equals)
# ============================================================================


def demo_ne_filter(collection):
    """
    $ne = NOT equal. Exclude specific values.
    Qdrant equivalent: Filter(must_not=[FieldCondition(key="dept", match=...)])
    """
    print("\n" + "=" * 60)
    print("📌 $ne (Not Equals)")

    results = collection.query(
        query_texts=["company policy"],
        n_results=5,
        where={"department": {"$ne": "hr"}},
    )

    print(f"   Documents NOT from HR department:")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['department']}] {doc[:60]}...")


# ============================================================================
# OPERATOR 3: $gt, $gte, $lt, $lte (Comparison)
# ============================================================================


def demo_comparison_filters(collection):
    """
    Numeric comparisons — useful for year, score, priority levels.
    """
    print("\n" + "=" * 60)
    print("📌 $gt / $gte / $lt / $lte (Comparison Operators)")

    # Get only 2025 documents
    results = collection.query(
        query_texts=["policy update"],
        n_results=10,
        where={"year": {"$gte": 2025}},
    )
    print(f"\n   Documents from 2025+: {len(results['documents'][0])} docs")

    # Get only older documents
    results_old = collection.query(
        query_texts=["policy"],
        n_results=10,
        where={"year": {"$lt": 2025}},
    )
    print(f"   Documents before 2025: {len(results_old['documents'][0])} docs")
    for doc, meta in zip(results_old["documents"][0], results_old["metadatas"][0]):
        print(f"   → [year:{meta['year']}] {doc[:60]}...")


# ============================================================================
# OPERATOR 4: $in / $nin (In / Not In)
# ============================================================================


def demo_in_filter(collection):
    """
    $in = match any value in the list. Like SQL's IN clause.
    $nin = match NONE of the values. Like SQL's NOT IN.

    Qdrant equivalent: no direct $in — use Filter(should=[...]) with multiple MatchValue
    Chroma wins here — much cleaner syntax.
    """
    print("\n" + "=" * 60)
    print("📌 $in / $nin (In / Not In)")

    # Find docs in specific categories
    results = collection.query(
        query_texts=["employee benefits"],
        n_results=10,
        where={"category": {"$in": ["leave", "benefits", "compensation"]}},
    )
    print(f"\n   Categories in ['leave', 'benefits', 'compensation']: {len(results['documents'][0])} docs")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['category']}] {doc[:60]}...")

    # Exclude certain categories
    results_nin = collection.query(
        query_texts=["company rule"],
        n_results=10,
        where={"category": {"$nin": ["onboarding", "reimbursement"]}},
    )
    print(f"\n   Excluding onboarding & reimbursement: {len(results_nin['documents'][0])} docs")


# ============================================================================
# OPERATOR 5: $and (Logical AND)
# ============================================================================


def demo_and_filter(collection):
    """
    $and = ALL conditions must be true.
    Qdrant equivalent: Filter(must=[cond1, cond2])
    """
    print("\n" + "=" * 60)
    print("📌 $and (Logical AND)")

    results = collection.query(
        query_texts=["policy"],
        n_results=10,
        where={
            "$and": [
                {"department": {"$eq": "hr"}},
                {"priority": {"$eq": "high"}},
                {"year": {"$gte": 2025}},
            ]
        },
    )
    print(f"   HR + high priority + 2025+: {len(results['documents'][0])} docs")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['priority']}] {doc[:60]}...")


# ============================================================================
# OPERATOR 6: $or (Logical OR)
# ============================================================================


def demo_or_filter(collection):
    """
    $or = ANY condition can be true.
    Qdrant equivalent: Filter(should=[cond1, cond2])
    """
    print("\n" + "=" * 60)
    print("📌 $or (Logical OR)")

    results = collection.query(
        query_texts=["important update"],
        n_results=10,
        where={
            "$or": [
                {"priority": {"$eq": "critical"}},
                {"priority": {"$eq": "high"}},
            ]
        },
    )
    print(f"   Critical OR High priority: {len(results['documents'][0])} docs")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['priority']}] {doc[:60]}...")


# ============================================================================
# OPERATOR 7: Nested $and + $or (Complex Queries)
# ============================================================================


def demo_complex_filter(collection):
    """
    Real enterprise queries = nested AND + OR combinations.
    Example: "(HR OR Legal) AND (high OR critical priority) AND (2025+)"
    """
    print("\n" + "=" * 60)
    print("📌 Complex Nested Filters")

    results = collection.query(
        query_texts=["company policy"],
        n_results=10,
        where={
            "$and": [
                {
                    "$or": [
                        {"department": {"$eq": "hr"}},
                        {"department": {"$eq": "legal"}},
                    ]
                },
                {
                    "$or": [
                        {"priority": {"$eq": "high"}},
                        {"priority": {"$eq": "critical"}},
                    ]
                },
                {"year": {"$gte": 2025}},
            ]
        },
    )
    print(f"   (HR|Legal) AND (high|critical) AND (2025+): {len(results['documents'][0])} docs")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['department']}|{meta['priority']}] {doc[:60]}...")


# ============================================================================
# OPERATOR 8: where_document (Full-Text Filter)
# ============================================================================


def demo_document_filter(collection):
    """
    where_document = filter on the actual text content (not metadata).
    This is UNIQUE to Chroma — Qdrant doesn't have this built-in.

    Operators:
    - $contains: document must contain this substring
    - $not_contains: document must NOT contain this substring
    """
    print("\n" + "=" * 60)
    print("📌 where_document (Text Content Filter)")

    # Find docs containing "leave"
    results = collection.query(
        query_texts=["employee benefit"],
        n_results=10,
        where_document={"$contains": "leave"},
    )
    print(f"\n   Documents containing 'leave': {len(results['documents'][0])}")
    for doc in results["documents"][0]:
        print(f"   → {doc[:70]}...")

    # Combine metadata + document filters
    results_combo = collection.query(
        query_texts=["policy"],
        n_results=10,
        where={"department": "hr"},
        where_document={"$not_contains": "quarterly"},
    )
    print(f"\n   HR docs NOT containing 'quarterly': {len(results_combo['documents'][0])}")


# ============================================================================
# RUN ALL FILTER DEMOS
# ============================================================================


def run_metadata_filtering():
    """
    Complete metadata filtering reference — sab operators cover.
    """
    print("\n" + "=" * 70)
    print("🚀 MODULE 1B: CHROMADB METADATA FILTERING — ALL OPERATORS")
    print("=" * 70)

    client, collection = setup_demo_collection()

    demo_eq_filter(collection)
    demo_ne_filter(collection)
    demo_comparison_filters(collection)
    demo_in_filter(collection)
    demo_and_filter(collection)
    demo_or_filter(collection)
    demo_complex_filter(collection)
    demo_document_filter(collection)

    print("\n" + "=" * 70)
    print("✅ ALL FILTER OPERATORS COVERED!")
    print("=" * 70)
    print("""
    📋 Quick Reference:
    ┌────────────┬────────────────────────────────────┐
    │ Operator   │ Use Case                           │
    ├────────────┼────────────────────────────────────┤
    │ $eq        │ Exact match (most common)          │
    │ $ne        │ Exclude specific value             │
    │ $gt/$gte   │ Numeric: greater than              │
    │ $lt/$lte   │ Numeric: less than                 │
    │ $in        │ Match any in list                  │
    │ $nin       │ Match none in list                 │
    │ $and       │ ALL conditions must be true        │
    │ $or        │ ANY condition can be true           │
    │ $contains  │ Text contains substring            │
    └────────────┴────────────────────────────────────┘
    """)

    # Cleanup
    client.delete_collection("company_docs")


if __name__ == "__main__":
    run_metadata_filtering()
