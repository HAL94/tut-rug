import re


def query_to_terms(query: str) -> list[str]:
    terms = re.findall(r"\b[\w']+\b", query)
    if not terms:
        return None

    or_query = " OR ".join(terms)

    return or_query


def normalize_bm25_query(query: str) -> str:
    # Replace punctuation with spaces, preserving word boundaries.
    return re.sub(r"[^\w\s]", " ", query).strip()
