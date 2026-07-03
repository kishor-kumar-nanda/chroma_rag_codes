"""
============================================================================
MODULE 1A: CHROMADB CRUD OPERATIONS — THE COMPLETE REFERENCE
============================================================================
Qdrant wala reference yaad hai? Waise hi yeh Chroma ka all-in-one hai.

🔥 POORA FLOW:
    Collection banao → Documents daalo (upsert) → Search karo →
    Update karo → Delete karo → Collection info check karo

🏢 ENTERPRISE REALITY CHECK:
    - Chroma = Developer-first, fastest to start, great DX
    - Qdrant = Production-first, Rust-powered, better filtering at scale
    - Pinecone = Zero-ops, fully managed, serverless
    - KEY INSIGHT: CRUD operations are nearly identical across all vector DBs.
                   Learn one, you know the pattern for all.

💀 THE TRASH LEGACY WAY:
    - Storing embeddings in PostgreSQL with pg_vector (slow, no HNSW)
    - Dumping vectors in JSON files (lol)
    - Using FAISS without persistence (restart = data gone 💀)

📈 SCALABILITY IMPACT:
    - Chroma handles ~1M vectors locally without breaking a sweat
    - Chroma Cloud (2026) scales to billions with serverless architecture
    - For 10M+ vectors with sub-10ms latency → consider Qdrant/Pinecone
============================================================================
"""

import chromadb
from chromadb.config import Settings

# ============================================================================
# 1. CLIENT INITIALIZATION — 3 MODES
# ============================================================================
# Chroma has 3 ways to connect:
#   a) EphemeralClient  → In-memory, data gone on restart (testing/learning)
#   b) PersistentClient → Saves to disk, survives restart (local dev)
#   c) HttpClient       → Connects to Chroma server (production)
# ============================================================================


def demo_client_modes():
    """
    Chroma ke 3 client modes demonstrate karta hai.

    Kab kaunsa use karna hai:
    - Learning/Tests → EphemeralClient (fast, no cleanup needed)
    - Local Dev      → PersistentClient (data save hota hai)
    - Production     → HttpClient (Docker container ya Chroma Cloud)
    """

    # --- MODE 1: Ephemeral (In-Memory) ---
    # Fastest, but data gone when script ends
    # Qdrant equivalent: QdrantClient(":memory:")
    ephemeral_client = chromadb.EphemeralClient()
    print("✅ EphemeralClient ready (in-memory, data temporary)")

    # --- MODE 2: Persistent (Disk) ---
    # Data survives restarts. Best for local development.
    # Qdrant equivalent: QdrantClient(path="./qdrant_data")
    persistent_client = chromadb.PersistentClient(path="./chroma_db")
    print("✅ PersistentClient ready (disk-backed, data survives restart)")

    # --- MODE 3: HTTP Client (Server) ---
    # Connects to a running Chroma server (Docker/Cloud)
    # Start server: chroma run --host localhost --port 8000
    # Qdrant equivalent: QdrantClient(host="localhost", port=6333)
    # Uncomment when you have a server running:
    # http_client = chromadb.HttpClient(host="localhost", port=8000)
    # print("✅ HttpClient ready (connected to Chroma server)")

    return ephemeral_client


# ============================================================================
# 2. CREATE COLLECTION
# ============================================================================
# Collection = Table in SQL, Index in Elasticsearch, Collection in MongoDB
#
# Chroma vs Qdrant comparison:
# ┌────────────────────┬──────────────────────┬──────────────────────────────┐
# │ Feature            │ Chroma               │ Qdrant                       │
# ├────────────────────┼──────────────────────┼──────────────────────────────┤
# │ Create Collection  │ get_or_create()      │ create_collection()          │
# │ Vector Size        │ Auto-detected        │ Must specify (size=1536)     │
# │ Distance Metric    │ Default: L2          │ Must specify (COSINE/EUCLID) │
# │ Built-in Embedding │ ✅ Yes (default)      │ ❌ No                        │
# └────────────────────┴──────────────────────┴──────────────────────────────┘
#
# Chroma ka advantage: tujhe vector size ya distance specify nahi karna padta.
# Auto-detect karta hai. But production mein explicitly set karna better hai.
# ============================================================================


def create_collection_demo(client: chromadb.ClientAPI):
    """
    Collection banata hai — Chroma mein yeh sabse pehla step hai.

    IMPORTANT METHODS:
    - create_collection()     → Error if already exists
    - get_or_create_collection() → Safe: create if not exists, get if exists
    - get_collection()        → Get existing, error if not found
    """

    # --- Basic: get_or_create (SAFEST — production mein hamesha yeh use karo) ---
    # Agar collection hai → get karo
    # Agar nahi hai → create karo
    # Qdrant mein tujhe manually check karna padta: collection_exists() + create_collection()
    collection = client.get_or_create_collection(
        name="infra_logs",
        metadata={
            "hnsw:space": "cosine",     # Distance metric: cosine (text ke liye best)
                                         # Options: "cosine", "l2" (euclidean), "ip" (inner product)
            "hnsw:M": 16,               # HNSW graph connectivity (higher = better recall, more memory)
            "hnsw:construction_ef": 100, # Build-time accuracy (higher = slower build, better index)
            "hnsw:search_ef": 50,        # Search-time accuracy (higher = slower search, better results)
        },
    )
    print(f"✅ Collection '{collection.name}' ready")
    print(f"   Count: {collection.count()} documents")

    return collection


# ============================================================================
# 3. ADD DOCUMENTS (UPSERT)
# ============================================================================
# Chroma ka magic: tujhe manually embedding banana zaruri nahi!
# Default embedding function built-in hai (all-MiniLM-L6-v2).
#
# But production mein → OpenAI/Cohere/HuggingFace embeddings use karo.
#
# Chroma accepts 3 types of input:
#   a) documents (raw text) → Chroma auto-embeds
#   b) embeddings (vectors) → You provide pre-computed vectors
#   c) Both → Store text + use your embeddings
#
# CRITICAL: IDs must be strings in Chroma (Qdrant uses integers)
# ============================================================================


def add_documents_demo(collection):
    """
    Documents add karta hai collection mein.

    Chroma mein 'upsert' behavior default hai:
    - Same ID → update ho jayega
    - New ID  → insert ho jayega
    Qdrant mein bhi same: upsert() use karte hain.
    """

    # --- Method 1: Add with auto-embedding (Chroma embeds for you) ---
    collection.add(
        documents=[
            "nginx server crashed on web-01 with OOM error",
            "Database connection pool exhausted on db-primary",
            "SSL certificate expiring in 7 days on api-gateway",
            "CPU usage at 95% on worker-03 for last 30 minutes",
            "Kubernetes pod restart loop detected in production namespace",
        ],
        metadatas=[
            {"server": "web-01", "severity": "critical", "environment": "production", "team": "platform"},
            {"server": "db-primary", "severity": "critical", "environment": "production", "team": "dba"},
            {"server": "api-gateway", "severity": "warning", "environment": "production", "team": "security"},
            {"server": "worker-03", "severity": "high", "environment": "production", "team": "platform"},
            {"server": "k8s-cluster", "severity": "critical", "environment": "production", "team": "devops"},
        ],
        ids=["log_1", "log_2", "log_3", "log_4", "log_5"],  # MUST be strings!
    )
    print(f"✅ Added 5 documents (auto-embedded by Chroma)")
    print(f"   Collection count: {collection.count()}")

    # --- Method 2: Upsert (add or update) ---
    # Same ID → updates the document. Production mein hamesha upsert use karo.
    collection.upsert(
        documents=["nginx server recovered on web-01, memory leak patched"],
        metadatas=[{"server": "web-01", "severity": "info", "environment": "production", "team": "platform"}],
        ids=["log_1"],  # Same ID as before → this UPDATES log_1
    )
    print("✅ Upserted log_1 (updated existing document)")

    # --- Method 3: Add with pre-computed embeddings ---
    # When you want to use OpenAI/Cohere embeddings instead of default
    # collection.add(
    #     embeddings=[[0.1, 0.2, 0.3, ...]],  # Your pre-computed vectors
    #     documents=["your text"],
    #     metadatas=[{"key": "value"}],
    #     ids=["custom_id"]
    # )

    return collection


# ============================================================================
# 4. SEARCH (QUERY)
# ============================================================================
# Chroma search = Qdrant search, but API is different:
#
# ┌──────────────────────┬──────────────────────────┬─────────────────────────┐
# │ Operation            │ Chroma                   │ Qdrant                  │
# ├──────────────────────┼──────────────────────────┼─────────────────────────┤
# │ Semantic search      │ collection.query()       │ client.search()         │
# │ Query input          │ query_texts=["..."]      │ query_vector=[0.1,...]  │
# │ Auto-embed query     │ ✅ Yes                    │ ❌ No                   │
# │ Top-K                │ n_results=5              │ limit=5                 │
# │ Filter               │ where={...}              │ query_filter=Filter()   │
# │ Score returned       │ distances (lower=better) │ score (higher=better)   │
# └──────────────────────┴──────────────────────────┴─────────────────────────┘
#
# IMPORTANT: Chroma returns DISTANCES (lower = more similar)
#            Qdrant returns SCORES (higher = more similar)
#            This is a common source of confusion!
# ============================================================================


def search_demo(collection):
    """
    Different types of search demonstrate karta hai.
    """

    print("\n" + "=" * 70)
    print("🔍 SEARCH DEMOS")
    print("=" * 70)

    # --- Basic Semantic Search ---
    results = collection.query(
        query_texts=["server crash production"],  # Chroma auto-embeds this
        n_results=3,                               # Top 3 results (like Qdrant's limit=3)
    )

    print("\n📌 Basic Semantic Search: 'server crash production'")
    for i, (doc, dist, meta) in enumerate(zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0]
    )):
        print(f"   {i+1}. [dist: {dist:.4f}] {doc}")
        print(f"      metadata: {meta}")

    # --- Search with Include options ---
    # Control what comes back: documents, embeddings, metadatas, distances
    results_with_embeddings = collection.query(
        query_texts=["database issue"],
        n_results=2,
        include=["documents", "metadatas", "distances", "embeddings"],
    )
    print(f"\n📌 Search with embeddings included:")
    print(f"   Embedding dimension: {len(results_with_embeddings['embeddings'][0][0])}")

    return results


# ============================================================================
# 5. FILTERED SEARCH (WHERE CLAUSE)
# ============================================================================
# Chroma ka filtering system — Qdrant se syntax alag hai but concept same.
#
# Chroma Filter Operators:
# ┌────────────┬─────────────────────────────────────────┐
# │ Operator   │ Example                                 │
# ├────────────┼─────────────────────────────────────────┤
# │ $eq        │ {"severity": {"$eq": "critical"}}       │
# │ $ne        │ {"severity": {"$ne": "info"}}           │
# │ $gt / $gte │ {"score": {"$gt": 0.8}}                 │
# │ $lt / $lte │ {"score": {"$lt": 0.5}}                 │
# │ $in        │ {"team": {"$in": ["devops", "platform"]}} │
# │ $nin       │ {"team": {"$nin": ["hr"]}}              │
# │ $and       │ {"$and": [cond1, cond2]}                │
# │ $or        │ {"$or": [cond1, cond2]}                 │
# └────────────┴─────────────────────────────────────────┘
#
# Qdrant equivalent: Filter(must=[FieldCondition(key="env", match=MatchValue(value="prod"))])
# Chroma is more Pythonic, Qdrant is more explicit.
#
# 🏢 ENTERPRISE NOTE: Qdrant applies filters BEFORE ANN search (pre-filtering).
#    Chroma applies filters AFTER ANN search (post-filtering).
#    At scale (10M+ vectors), pre-filtering is significantly faster.
# ============================================================================


def filtered_search_demo(collection):
    """
    Metadata filtering ke saath search — yeh enterprise RAG ka backbone hai.
    """

    print("\n" + "=" * 70)
    print("🔍 FILTERED SEARCH DEMOS")
    print("=" * 70)

    # --- Filter 1: Simple equality ---
    # Qdrant equivalent: Filter(must=[FieldCondition(key="severity", match=MatchValue(value="critical"))])
    results = collection.query(
        query_texts=["system failure"],
        n_results=3,
        where={"severity": "critical"},  # Shorthand for {"severity": {"$eq": "critical"}}
    )
    print(f"\n📌 Filter: severity='critical'")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → {doc} (server: {meta['server']})")

    # --- Filter 2: AND condition ---
    # Qdrant equivalent: Filter(must=[cond1, cond2])
    results = collection.query(
        query_texts=["issue"],
        n_results=3,
        where={
            "$and": [
                {"severity": {"$eq": "critical"}},
                {"team": {"$eq": "platform"}},
            ]
        },
    )
    print(f"\n📌 Filter: severity='critical' AND team='platform'")
    for doc in results["documents"][0]:
        print(f"   → {doc}")

    # --- Filter 3: OR condition ---
    # Qdrant equivalent: Filter(should=[cond1, cond2])
    results = collection.query(
        query_texts=["alert"],
        n_results=5,
        where={
            "$or": [
                {"team": {"$eq": "devops"}},
                {"team": {"$eq": "security"}},
            ]
        },
    )
    print(f"\n📌 Filter: team='devops' OR team='security'")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"   → [{meta['team']}] {doc}")

    # --- Filter 4: IN operator (multiple values) ---
    # Qdrant: no direct equivalent, you use should=[] with multiple MatchValue
    results = collection.query(
        query_texts=["problem"],
        n_results=5,
        where={"team": {"$in": ["platform", "dba", "devops"]}},
    )
    print(f"\n📌 Filter: team IN ['platform', 'dba', 'devops']")
    print(f"   Found: {len(results['documents'][0])} results")

    # --- Filter 5: Document content filter (where_document) ---
    # This filters on the actual document text, not metadata!
    # Qdrant doesn't have this — you'd need to filter post-retrieval.
    results = collection.query(
        query_texts=["server"],
        n_results=5,
        where_document={"$contains": "nginx"},  # Only docs containing "nginx"
    )
    print(f"\n📌 Document filter: contains 'nginx'")
    for doc in results["documents"][0]:
        print(f"   → {doc}")


# ============================================================================
# 6. RETRIEVE (GET BY ID)
# ============================================================================
# Direct fetch by ID — no vector search involved.
# Qdrant equivalent: client.retrieve(collection_name="...", ids=[1])
# ============================================================================


def retrieve_demo(collection):
    """
    ID se direct fetch — search se alag hai yeh.
    Search = "meaning se milta julta dhundo"
    Retrieve = "mujhe exactly yeh ID wala chahiye"
    """

    print("\n" + "=" * 70)
    print("📦 RETRIEVE (GET) DEMOS")
    print("=" * 70)

    # --- Get specific IDs ---
    result = collection.get(
        ids=["log_1", "log_3"],
        include=["documents", "metadatas"],
    )
    print("\n📌 Get by IDs: ['log_1', 'log_3']")
    for doc_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
        print(f"   {doc_id}: {doc} → {meta}")

    # --- Get ALL documents ---
    all_docs = collection.get(include=["documents", "metadatas"])
    print(f"\n📌 Get ALL: {len(all_docs['ids'])} documents in collection")

    # --- Get with filter (no vector search, just metadata filter) ---
    filtered = collection.get(
        where={"severity": "critical"},
        include=["documents", "metadatas"],
    )
    print(f"\n📌 Get with filter (severity='critical'): {len(filtered['ids'])} docs")
    for doc in filtered["documents"]:
        print(f"   → {doc}")


# ============================================================================
# 7. UPDATE DOCUMENTS
# ============================================================================
# Chroma mein update = upsert (same ID ke saath dubara add karo).
# Qdrant mein bhi same concept: upsert() with same ID → updates.
# ============================================================================


def update_demo(collection):
    """
    Documents update karta hai — Chroma mein upsert = update.
    """

    print("\n" + "=" * 70)
    print("✏️ UPDATE DEMOS")
    print("=" * 70)

    # Check before update
    before = collection.get(ids=["log_3"], include=["documents", "metadatas"])
    print(f"\n📌 BEFORE update (log_3): {before['documents'][0]}")

    # --- Update document + metadata ---
    collection.update(
        ids=["log_3"],
        documents=["SSL certificate renewed successfully on api-gateway"],
        metadatas=[{"server": "api-gateway", "severity": "info", "environment": "production",
                    "team": "security", "resolved": True}],
    )

    # Check after update
    after = collection.get(ids=["log_3"], include=["documents", "metadatas"])
    print(f"📌 AFTER update (log_3):  {after['documents'][0]}")
    print(f"   New metadata: {after['metadatas'][0]}")


# ============================================================================
# 8. DELETE DOCUMENTS
# ============================================================================
# Multiple ways to delete in Chroma:
#   a) By IDs → delete specific documents
#   b) By filter → delete all matching a condition
#   c) Delete collection → nuke everything
#
# Qdrant equivalent:
#   a) client.delete(points_selector=[1,2,3])
#   b) client.delete(points_selector=FilterSelector(filter=...))
#   c) client.delete_collection("name")
# ============================================================================


def delete_demo(collection, client):
    """
    Delete operations — IDs se ya filter se.
    """

    print("\n" + "=" * 70)
    print("🗑️ DELETE DEMOS")
    print("=" * 70)

    count_before = collection.count()
    print(f"\n📌 Count BEFORE delete: {count_before}")

    # --- Delete by IDs ---
    collection.delete(ids=["log_5"])
    print(f"📌 Deleted log_5. Count now: {collection.count()}")

    # --- Delete by filter ---
    collection.delete(where={"severity": "info"})
    print(f"📌 Deleted all severity='info'. Count now: {collection.count()}")

    # --- Delete entire collection ---
    client.delete_collection("infra_logs")
    print("📌 Deleted entire 'infra_logs' collection")

    # Verify
    collections = client.list_collections()
    print(f"📌 Remaining collections: {[c.name for c in collections]}")


# ============================================================================
# 9. COLLECTION INFO / HEALTH CHECK
# ============================================================================
# Qdrant equivalent: client.get_collection("name") → points_count, status, etc.
# ============================================================================


def collection_info_demo(client):
    """
    Collection ki info check karo — monitoring ke liye useful.
    """

    print("\n" + "=" * 70)
    print("ℹ️ COLLECTION INFO")
    print("=" * 70)

    # Create a fresh collection for this demo
    col = client.get_or_create_collection("demo_collection")
    col.add(
        documents=["test doc 1", "test doc 2"],
        ids=["t1", "t2"],
    )

    # --- Collection count ---
    print(f"\n📌 Collection: {col.name}")
    print(f"   Document count: {col.count()}")

    # --- Get collection metadata ---
    print(f"   Metadata: {col.metadata}")

    # --- List all collections ---
    all_collections = client.list_collections()
    print(f"\n📌 All collections: {[c.name for c in all_collections]}")

    # --- Peek (quick sample) ---
    peek = col.peek(limit=2)
    print(f"\n📌 Peek (sample 2 docs):")
    for doc_id, doc in zip(peek["ids"], peek["documents"]):
        print(f"   {doc_id}: {doc}")

    # Cleanup
    client.delete_collection("demo_collection")


# ============================================================================
# 🎯 COMPLETE FLOW — RUN EVERYTHING
# ============================================================================
# Collection banao → Documents daalo → Search karo → Filter lagao →
# Retrieve karo → Update karo → Delete karo → Info check karo
# ============================================================================


def run_chroma_crud():
    """
    Complete ChromaDB CRUD flow — ek baar mein sab demonstrate.
    """

    print("\n" + "=" * 70)
    print("🚀 MODULE 1A: CHROMADB CRUD — COMPLETE REFERENCE")
    print("=" * 70)

    # 1. Initialize client
    client = demo_client_modes()

    # 2. Create collection
    collection = create_collection_demo(client)

    # 3. Add documents
    add_documents_demo(collection)

    # 4. Search
    search_demo(collection)

    # 5. Filtered search
    filtered_search_demo(collection)

    # 6. Retrieve by ID
    retrieve_demo(collection)

    # 7. Update
    update_demo(collection)

    # 8. Delete
    delete_demo(collection, client)

    # 9. Collection info
    collection_info_demo(client)

    print("\n" + "=" * 70)
    print("✅ CRUD COMPLETE! Yeh sab Chroma operations cover ho gaye.")
    print("=" * 70)
    print("""
    🎯 Flow Summary:
    EphemeralClient/PersistentClient/HttpClient
        ↓
    get_or_create_collection (with HNSW config)
        ↓
    add / upsert (documents + metadata + IDs)
        ↓
    query (semantic search + where filters)
        ↓
    get (direct fetch by ID)
        ↓
    update / upsert (modify existing docs)
        ↓
    delete (by ID / by filter / entire collection)
        ↓
    count / peek / list_collections (monitoring)
    """)


if __name__ == "__main__":
    run_chroma_crud()
