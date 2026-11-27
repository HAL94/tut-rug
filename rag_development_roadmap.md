# RAG Development Roadmap: GitLab Handbook Q&A Assistant

## Objective

Build a retrieval-augmented generation (RAG) application that answers HR
and company-policy questions using the GitLab Open Handbook as its
knowledge base.

The roadmap prioritizes retrieval quality, traceability, and reliable
abstention. Implement each stage independently where possible, and
evaluate it against a fixed question set before moving on.

------------------------------------------------------------------------

## 1. Establish a retrieval baseline

Before tuning anything, create a repeatable baseline so changes can be
measured.

### Initial pipeline

1.  Parse handbook pages into clean text or Markdown.
2.  Split the content into chunks.
3.  Generate an embedding for each chunk.
4.  Store chunks, metadata, and embeddings in PostgreSQL with pgvector.
5.  Embed the user's question.
6.  Retrieve the nearest chunks.
7.  Pass the retrieved context to the LLM with instructions to answer
    only from that context.

### Initial chunking configuration

A reasonable starting point is:

``` python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)
```

Treat these values as a baseline, not universal defaults. The
appropriate chunk size depends on the embedding model, document
structure, and typical answer length.

For handbook content:

-   Split on Markdown headings where practical, rather than treating the
    page as an undifferentiated string.
-   Keep a heading with the text belonging to that section.
-   Avoid splitting a table, list, or tightly related set of paragraphs
    across chunks.
-   Preserve parent headings, not just the deepest heading.
-   Keep the original page URL and section path for traceability.

Do not change chunk size, embedding model, and retrieval strategy
simultaneously. Otherwise, it becomes difficult to identify what caused
an improvement or regression.

### Baseline retrieval query

For cosine distance, pgvector's `<=>` operator returns cosine distance.
A commonly used similarity conversion is:

``` sql
1 - (embedding <=> :query_embedding)
```

Example:

``` sql
SELECT
    id,
    document_id,
    section_path,
    content,
    1 - (embedding <=> :query_embedding) AS similarity
FROM document_chunks
ORDER BY embedding <=> :query_embedding
LIMIT 5;
```

Confirm that the query operator matches the metric used to build the
vector index. If embeddings are not normalized, do not assume other
distance metrics or score conversions are interchangeable.

Record the top-K results, their scores, and whether each chunk is
genuinely useful for answering the question.

------------------------------------------------------------------------

## 2. Add document and section metadata

**Priority: high.** Metadata makes retrieval filterable, explainable,
and easier to evaluate.

Recommended chunk metadata:

  -------------------------------------------------------------------------------------------------
  Field                   Example                                           Purpose
  ----------------------- ------------------------------------------------- -----------------------
  `document_id`           `product` or `finance-travel`                     Stable identifier for
                                                                            the source page

  `document_title`        `GitLab Product Handbook`                         Human-readable source
                                                                            title

  `source_url`            `https://handbook.gitlab.com/handbook/product/`   Provenance and
                                                                            citations

  `section_path`          `Product Team > Product Team Mission`             Heading hierarchy

  `section_title`         `Product Team Mission`                            Useful for filtering
                                                                            and contextual
                                                                            embeddings

  `parent_section`        `Product Team`                                    Preserve broader
                                                                            context

  `chunk_index`           `4`                                               Original order within
                                                                            the document

  `content`               Chunk text                                        Text passed to the LLM

  `embedding`             Vector                                            Semantic retrieval

  `content_hash`          SHA-256 hash                                      Detect unchanged or
                                                                            duplicate content

  `source_updated_at`     Timestamp, if available                           Track source freshness
  -------------------------------------------------------------------------------------------------

A separate `documents` table can hold page-level information, while
`document_chunks` references it through `document_id`.

### Document-scoped and global retrieval

Support both modes:

-   **Document-scoped retrieval:** search only the document named by a
    test case. This is useful for evaluating one supplied page in
    isolation.
-   **Global retrieval:** search all indexed handbook pages. This is the
    normal behavior for an assistant that can answer across the
    handbook.

For example, a question about vacation days may be unanswerable in the
Travel page but answerable elsewhere in the handbook. Do not label it
globally unanswerable merely because one page does not cover it.

A document-scoped query can filter by `document_id`:

``` sql
SELECT
    content,
    1 - (embedding <=> :query_embedding) AS similarity
FROM document_chunks
WHERE document_id = :document_id
ORDER BY embedding <=> :query_embedding
LIMIT 5;
```

Use parameterized SQL rather than interpolating user-provided values
into SQL strings.

------------------------------------------------------------------------

## 3. Introduce a similarity threshold and retrieval fallback

**Priority: high.** Thresholding helps reject weak matches, but it is
not a complete relevance detector.

For cosine distance, a similarity score can be calculated as
`1 - cosine_distance`. A useful initial experiment is to test a
threshold around **0.70**, then compare it with **0.65, 0.75, and 0.80**
on your own evaluation set.

These are experimental starting points only. Similarity scores are not
probabilities, and their useful range varies with the embedding model,
corpus, text length, and query formulation.

### Example

``` sql
SELECT
    id,
    content,
    1 - (embedding <=> :query_embedding) AS similarity
FROM document_chunks
WHERE 1 - (embedding <=> :query_embedding) >= :threshold
ORDER BY embedding <=> :query_embedding
LIMIT 5;
```

### Important cautions

-   Do not choose a threshold based on one question.
-   A high threshold can discard the correct answer.
-   A lower threshold can admit semantically related but non-answering
    chunks.
-   A top result with a high score can still be wrong, as seen in the
    Product Handbook mission test.
-   With approximate indexes such as HNSW or IVFFlat, understand how
    index search and filtering affect candidate retrieval. Compare
    approximate results with exact search on a representative sample.

### Recommended fallback behavior

If no result meets the threshold:

1.  Do not send arbitrary low-scoring chunks to the answer-generation
    model.
2.  Either return an insufficient-context response, or run a carefully
    designed fallback such as hybrid retrieval or a broader candidate
    search.
3.  Keep the fallback bounded; do not silently lower the threshold until
    something is returned.

Evaluate threshold choices using both answerable and unanswerable
questions.

------------------------------------------------------------------------

## 4. Preserve heading context and experiment with contextual embeddings

**Priority: high.** Handbook pages are structured documents. Headings
often carry important meaning that may be lost when chunks are split.

For example, prefer:

``` text
Document: GitLab Product Handbook
Section: Product Team > Product Team Mission

We create products and experiences that customers love and value.
```

over a body-only chunk:

``` text
We create products and experiences that customers love and value.
```

### Recommended approach

-   Keep the original Markdown heading hierarchy during parsing.
-   Include relevant heading context in the text used to create
    embeddings.
-   Store the original body text separately so the LLM can receive
    clean, readable source content.
-   Avoid adding excessive metadata or unrelated page text to every
    chunk.

This is often called contextual chunking or contextualized embeddings.
It can help the embedding represent what a passage is about, not just
the words inside it.

### Controlled experiment

Compare:

-   **A:** embeddings generated from the current chunk body.
-   **B:** embeddings generated from document title + section path +
    chunk body.

Use the same embedding model, questions, chunking, and distance metric.
Compare whether the correct section moves up the ranking, and check that
unrelated questions do not regress.

------------------------------------------------------------------------

## 5. Add hybrid search: vector search + full-text search

**Priority: high.** Hybrid search combines semantic retrieval with
lexical retrieval.

### Why combine them?

Vector search can retrieve passages that express the same idea using
different words. Keyword/full-text search can favor exact terms, names,
policy labels, and section terminology.

For a handbook, both are useful:

-   A user may ask about "time off" while the page says "leave".
-   A question may mention a specific policy name or team handle.
-   A heading may contain the exact phrase needed to identify a section.

PostgreSQL full-text search can provide lexical retrieval without
introducing another search service.

### PostgreSQL full-text search

A generated `tsvector` column can be indexed with GIN:

``` sql
ALTER TABLE document_chunks
ADD COLUMN search_vector tsvector
GENERATED ALWAYS AS (
    setweight(
        to_tsvector('english', coalesce(section_path, '')),
        'A'
    ) ||
    setweight(
        to_tsvector('english', coalesce(content, '')),
        'B'
    )
) STORED;

CREATE INDEX idx_document_chunks_search
ON document_chunks
USING GIN(search_vector);
```

This example gives section headings a higher weight than body content.
Adjust the weighting and language configuration to suit your data. If
you change the source columns or expression, update the generated column
accordingly.

Example lexical query:

``` sql
SELECT
    id,
    content,
    ts_rank_cd(
        search_vector,
        websearch_to_tsquery('english', :query)
    ) AS text_rank
FROM document_chunks
WHERE search_vector @@ websearch_to_tsquery('english', :query)
ORDER BY text_rank DESC
LIMIT 20;
```

`websearch_to_tsquery` supports a more search-engine-like query syntax
than `plainto_tsquery`. Test how it handles your actual user questions.

### What is Reciprocal Rank Fusion (RRF)?

Vector search and full-text search produce scores on different scales.
For example, a cosine similarity of `0.78` is not directly comparable to
a PostgreSQL `ts_rank` score of `0.12`.

RRF avoids adding those incompatible scores. Instead, it combines each
retriever's **rank position**.

The formula is:

\[ RRF(d) = `\sum`{=tex}\_{r `\in `{=tex}R}
`\frac{1}{k + rank_r(d)}`{=tex} \]

Where:

-   `d` is a candidate chunk.
-   `R` is the set of retrievers, such as vector search and full-text
    search.
-   `rank_r(d)` is the position of the chunk in retriever `r`'s result
    list (rank 1 is best).
-   `k` is a smoothing constant, commonly set to 60.

A chunk ranked highly by both retrievers receives a stronger combined
score. A chunk that appears in only one result list can still be
included, but usually receives a lower combined score.

#### Simple example

Suppose the two retrievers return:

  Chunk      Vector rank   Full-text rank
  ------- -------------- ----------------
  A                    1                8
  B                    3                1
  C                    2     Not returned
  D         Not returned                2

With `k = 60`:

-   A: `1/61 + 1/68`
-   B: `1/63 + 1/61`
-   C: `1/62`
-   D: `1/62`

The combined ranking rewards evidence from both retrieval methods rather
than treating either retriever's raw score as directly comparable.

### Practical RRF workflow

1.  Run vector search and retrieve, for example, the top 20--30
    candidates.
2.  Run full-text search and retrieve the top 20--30 candidates.
3.  Merge candidates by chunk ID.
4.  Calculate the RRF score using each candidate's rank in each result
    list.
5.  Sort by RRF score and keep the best candidates.
6.  Optionally pass those candidates to a reranker.

The candidate counts are starting values to tune, not fixed
requirements. Make sure each retriever uses the same metadata filters
and document scope when comparing their results.

RRF is a ranking-fusion method, not an answerability test. A combined
top result can still be irrelevant.

------------------------------------------------------------------------

## 6. Add a reranking stage

**Priority: medium, after baseline and hybrid search.**

A reranker takes the user's question and candidate chunks, then scores
how relevant each chunk is to that specific question.

A common option is a cross-encoder:

-   Embedding retrieval encodes the query and chunks separately, then
    compares vectors.
-   A cross-encoder evaluates the query and a candidate chunk together.

### Suggested pipeline

1.  Retrieve a larger candidate set using vector search or hybrid
    search.
2.  Pass the question and each candidate chunk to the reranker.
3.  Sort candidates by reranker score.
4.  Keep the best 3--5 chunks, subject to evaluation.
5.  Pass the selected context to the answer-generation model.

Models worth investigating include BGE Reranker models and hosted
reranking services such as Cohere Rerank. Check model requirements,
language support, licensing, latency, and hardware needs before choosing
one.

Do not add a reranker simply because it is more sophisticated. Measure
whether it improves Recall@K, MRR, answer correctness, and latency on
your evaluation set.

------------------------------------------------------------------------

## 7. Consider parent-child retrieval

**Priority: medium.** This is useful when small chunks retrieve well but
do not contain enough surrounding context to answer accurately.

Create:

-   **Parent sections:** larger logical units, such as a complete
    handbook subsection.
-   **Child chunks:** smaller passages embedded and searched
    independently.

Each child stores a reference to its parent. Retrieve relevant children,
then provide the parent section or a carefully selected surrounding
passage to the LLM.

Benefits:

-   Smaller passages can improve retrieval precision.
-   Parent context can preserve qualifications, definitions, and nearby
    details.
-   The LLM receives more complete context after retrieval.

Avoid returning an entire large page when only a small section is
relevant. Keep the expanded context within a reasonable token budget.

------------------------------------------------------------------------

## 8. Add answerability checks and grounded answer generation

**Priority: high before production.** Retrieval relevance and answer
generation are separate problems. A retrieved passage can be related to
the question without containing the answer.

Use an answer-generation prompt with rules such as:

``` text
You are an assistant answering questions using the supplied handbook context.

Use only the supplied context to answer.

Before answering, determine whether the context contains sufficient
evidence to answer the question.

Do not treat topical or semantic similarity as proof that the answer
is present.

Do not use general knowledge to fill gaps.

If the supplied context does not contain sufficient evidence, say:
"I don't have sufficient information in the provided handbook context."

Cite the source document and section for each substantive answer.
If sources conflict or are ambiguous, explain that rather than guessing.
```

The prompt helps, but it does not guarantee correct abstention. Evaluate
it with questions that are genuinely unanswerable in the active
retrieval scope.

For a global handbook assistant, a question is unanswerable only if the
indexed corpus does not contain sufficient evidence---not merely because
one page does not contain it.

------------------------------------------------------------------------

## 9. Build a retrieval evaluation dataset

**Priority: essential.** Use a fixed set of questions to measure every
change.

For each test case, record:

  -----------------------------------------------------------------------
  Field                               Description
  ----------------------------------- -----------------------------------
  `question`                          User's test question

  `scope`                             Specific `document_id` or global
                                      corpus

  `answerable`                        Whether the expected scope contains
                                      the answer

  `expected_document_id`              Expected source document

  `expected_section`                  Expected section or heading

  `must_contain`                      Answer phrases or key facts used
                                      for lightweight validation

  `relevant_chunk_ids`                One or more chunks that contain
                                      sufficient evidence
  -----------------------------------------------------------------------

Example:

``` python
{
    "question": "What customer outcome does GitLab's Product Team aim to achieve?",
    "scope": "product",
    "answerable": True,
    "expected_document_id": "product",
    "expected_section": "Product Team Mission",
    "must_contain": [
        "products and experiences",
        "customers love and value",
    ],
    "relevant_chunk_ids": [/* IDs from your indexed data */],
}
```

Use `must_contain` as a simple validation aid, not as the only measure
of answer quality. A correct answer can use different wording.

### Metrics worth tracking

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Precision@K                         Fraction of the top K retrieved
                                      chunks that are relevant

  Recall@K                            Fraction of known relevant chunks
                                      found in the top K

  MRR (Mean Reciprocal Rank)          How highly the first relevant chunk
                                      is ranked

  nDCG@K                              Ranking quality when relevance has
                                      multiple grades

  Answer correctness                  Whether the generated answer is
                                      factually supported

  Abstention accuracy                 Whether the assistant correctly
                                      answers or declines

  Citation correctness                Whether cited sources actually
                                      support the answer
  -----------------------------------------------------------------------

For a small initial dataset, manually label relevance for each retrieved
chunk. This helps reveal whether a result is genuinely useful, partially
useful, or unrelated.

### Evaluate retrieval separately from generation

Track two distinct outcomes:

1.  **Retrieval success:** Did the correct evidence appear near the top?
2.  **Generation success:** Given the evidence, did the LLM produce a
    correct, grounded answer?

If the relevant chunk is missing, investigate parsing, chunking,
embeddings, filters, and retrieval. If it is present but the answer is
wrong, investigate context assembly, prompt instructions, and
generation.

------------------------------------------------------------------------

## 10. Recommended implementation order

  -----------------------------------------------------------------------
  Stage                   Work                    Priority
  ----------------------- ----------------------- -----------------------
  1                       Establish baseline and  Essential
                          fixed evaluation        
                          questions               

  2                       Add document and        High
                          section metadata        

  3                       Test similarity         High
                          thresholds and fallback 
                          behavior                

  4                       Preserve headings; test High
                          contextual embeddings   

  5                       Implement PostgreSQL    High
                          full-text + vector      
                          hybrid search with RRF  

  6                       Add reranking and       Medium
                          measure its benefit     

  7                       Experiment with         Medium
                          parent-child retrieval  

  8                       Add grounded answer and Essential before
                          abstention checks       production

  9                       Expand evaluation and   Ongoing
                          regression testing      
  -----------------------------------------------------------------------

### Suggested first threshold experiment

Start by comparing cosine-similarity thresholds of:

-   `0.65`
-   `0.70`
-   `0.75`
-   `0.80`

Measure precision, recall, and abstention behavior on the same test set.
Select a threshold based on the trade-off you want, rather than choosing
the highest value.

If the threshold removes all candidates, the application should abstain
or use a defined fallback. It should not automatically pass the
lowest-scoring result to the LLM.

------------------------------------------------------------------------

## 11. Practical recommendations for the current GitLab Handbook project

Based on the Product Handbook retrieval experiment:

-   The `Welcome to the Product Team Handbook` chunk scored about
    `0.797` for the broad mission question, while the correct mission
    chunk appeared lower in the top five.
-   An indirect semantic query about the customer outcome retrieved the
    correct chunk.
-   This demonstrates that the nearest vector is not necessarily the
    chunk that answers the question.
-   It does not, by itself, prove that the embedding model or chunk size
    is defective.

For the next iteration, I recommend:

1.  Inspect the complete `Product Team Mission` chunk and verify that
    its heading and parent heading are preserved.
2.  Compare the mission chunk's and Welcome chunk's similarity scores
    across several query formulations.
3.  Test embeddings generated from
    `document_title + section_path + chunk_content`.
4.  Add document and section metadata, and support document-scoped
    evaluation.
5.  Implement full-text search and RRF after the baseline experiment.
6.  Only then assess whether reranking is needed.

Keep the current `chunk_size=1000` and `chunk_overlap=100` until the
experiments provide evidence that changing them helps.

## References

-   [pgvector documentation](https://github.com/pgvector/pgvector)
-   [PostgreSQL full-text search
    documentation](https://www.postgresql.org/docs/current/textsearch.html)
-   [LangChain
    RecursiveCharacterTextSplitter](https://python.langchain.com/docs/concepts/text_splitters/)
-   [BGE Reranker models](https://huggingface.co/BAAI)
