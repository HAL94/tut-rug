from app.rag.domain.source import DataSource

DOCUMENTS = [
    DataSource(
        file_name="ama_data.pdf",
        source_url="https://handbook.gitlab.com/handbook/company/amas/",
        category="Communication",
        department="Company",
    ),
    DataSource(
        file_name="product_data.pdf",
        source_url="https://handbook.gitlab.com/handbook/product/",
        category="Product",
        department="Product",
    ),
    DataSource(
        file_name="travel_data.pdf",
        source_url="https://handbook.gitlab.com/handbook/finance/travel/",
        category="Travel",
        department="Finance",
    ),
]
evaluation_set = [
    # ───────────── TRAVEL ─────────────
    {
        "id": "travel_001",
        "question": "Which team should an employee contact if they feel unsafe traveling to a particular location on behalf of GitLab?",
        "category": "direct",
        "answerable": True,
        "relevant_chunk_ids": [545, 548],  # Fill in after verifying chunks
        "must_contain": ["People Safety & Security", "PSS"],
        "expected_answer": "Contact People Safety & Security (PSS).",
    },
    {
        "id": "travel_002",
        "question": "What should an employee do if border officials demand their laptop password during a business trip?",
        "category": "indirect",
        "answerable": True,
        "relevant_chunk_ids": [556],
        "must_contain": ["comply", "Security on-call"],
        "expected_answer": "Comply with the demand and contact Security on-call.",
    },
    {
        "id": "travel_003",
        "question": "How many annual vacation days are provided to employees, and can unused days be carried over?",
        "category": "unanswerable",
        "answerable": False,
        "relevant_chunk_ids": [],
        "must_contain": [],
        "expected_answer": None,
    },
    # ───────────── PRODUCT ─────────────
    {
        "id": "product_001",
        "question": "What is the primary mission of GitLab's Product Team?",
        "category": "direct",
        "answerable": True,
        "relevant_chunk_ids": [530],
        "must_contain": ["products and experiences", "customers love and value"],
        "expected_answer": "Create products and experiences customers love and value.",
    },
    {
        "id": "product_002",
        "question": "What outcome does GitLab's Product organization aim to achieve for its customers?",
        "category": "indirect",
        "answerable": True,
        "relevant_chunk_ids": [530],
        "must_contain": ["products and experiences", "customers love and value"],
        "expected_answer": "Deliver products and experiences customers love and value.",
    },
    {
        "id": "product_003",
        "question": "How many annual vacation days can GitLab employees carry over into the following year?",
        "category": "unanswerable",
        "answerable": False,
        "relevant_chunk_ids": [],
        "must_contain": [],
        "expected_answer": None,
    },
    # ───────────── AMA ─────────────
    {
        "id": "ama_001",
        "question": "How often is the CEO AMA held?",
        "category": "direct",
        "answerable": True,
        "relevant_chunk_ids": [521],  # Fill in after verifying chunks
        "must_contain": ["Monthly"],
    },
    {
        "id": "ama_002",
        "question": "Who moderates AMAs?",
        "category": "direct",
        "answerable": True,
        "relevant_chunk_ids": [527],  # Fill in after verifying chunks
        "must_contain": ["EBA Team", "moderate"],
    },
    {
        "id": "ama_003",
        "question": "What is the recurring cadence of the CEO's town hall-style Q&A?",
        "category": "Indirect",
        "answerable": True,
        "relevant_chunk_ids": [521],  # Fill in after verifying chunks
        "must_contain": ["Monthly"],
    },
    {
        "id": "ama_004",
        "question": "Who is the DRI for the CEO AMA?",
        "category": "direct",
        "answerable": True,
        "relevant_chunk_ids": [521],  # Fill in after verifying chunks
        "must_contain": ["EBA to CEO"],
    },
    # ───────────── Unrelated ─────────────
    {
        "id": "ama_005",
        "question": "What's the best pizza in town?",
        "category": "unrelated",
        "answerable": False,
        "relevant_chunk_ids": [],  # Fill in after verifying chunks
        "must_contain": [],
    },
]
