# Questions
Instead of eyeballing results, we will rely on a repeatable script for evaluation containing a pre-defined expected answer.

QUESTIONS = [
    {"q": "How often is the CEO AMA held?",        "must_contain": ["Monthly"]},
    {"q": "Who moderates AMAs?",                    "must_contain": ["EBA Team", "moderate"]},
    {"q": "Can my family attend an AMA?",           "must_contain": ["family and friends"]},
    {"q": "Who is the DRI for the CEO AMA?",        "must_contain": ["EBA to CEO"]},
    {"q": "What's the best pizza in town?",         "must_contain": None},  # should find nothing relevant
]

# Success vs Failure

Success has three levels, from basic to strict:

1. Hit@3: a correct chunk appears in the top 3.
2. Rank: how high it is (1 is ideal). If you average 1/rank across questions, that’s MRR, which you’ll formalize in Stage 7.
3. Completeness: the chunk contains the whole answer, not half of it. This one needs your own judgment, and it’s where chunking differences show up.


For this stage, “success” is just a comparison: strategy A has hit@3 on 5/5 and strategy B on 3/5. With 5 questions it’s a signal, not proof.

Failures fall into four buckets, and the order of diagnosis matters. For every miss, ask these questions in sequence:

| Question | If the answer is “no” | Failure type |
| :--- | :--- | :--- |
| Is the correct text in the parsed document at all? | Table missing, text garbled, glued words | Parsing |
| Is the answer fully inside a single chunk? | Answer split across chunks, or the chunk is mixed with an unrelated section, or it’s over 256 tokens and truncated | Chunking |
| Does that chunk appear in the top 5? | Wrong chunks outrank it, or the query uses words the chunk doesn’t (e.g. “PTO” vs “paid time off”) | Retrieval |
| Given the right chunk, is the LLM’s answer right? | Hallucination or ignoring context | Generation (Stage 4) |


# Evalaution 1
Strategy: hybrid chunker from docling
Max tokens: 512
Model Name: "sentence-transformers/all-MiniLM-L6-v2"


## Query 1
How often is the CEO AMA held?
| Property | Value
| :--- | :---
| rank: | 0
| top_score: | 0.6396721220211922 |
| content: | While most AMAs only occur once or as requested, some AMAs are scheduled regularly. AMA with the CEO, DRI = EBA to CEO. AMA with the CEO, AMA Frequency = Monthly. AMA with the CEO, Alternate Hosts = N/A. AMA with the CEO, | Scheduling DRI = EBA to CEO |
| distance_method: | <=> |


## Query 2
Who moderates AMAs?
| Property | Value
| :--- | :---
| rank: | None
| top_score: | 0.47358620009340124 |
| content: | An AMA (Ask Me Anything) is a session for team members to ask a specific individual or group of individuals questions either generally or on a specific topic.
Examples include a specific executive member, a particular project, quarterly report follow-up, and regarding a significant policy change at GitLab. |
| distance_method: | <=> |


## Query 3
Can my family attend an AMA?
| Property | Value
| :--- | :---
| rank: | 2
| top_score: | 0.45279076976831223 |
| content: | An AMA (Ask Me Anything) is a session for team members to ask a specific individual or group of individuals questions either generally or on a specific topic.
Examples include a specific executive member, a particular project, quarterly report follow-up, and regarding a significant policy change at GitLab. |
| distance_method: | <=> |


## Query 4
Who is the DRI for the CEO AMA?
| Property | Value
| :--- | :---
| rank: | 0
| top_score: | 0.6510618925094604 |
| content: | While most AMAs only occur once or as requested, some AMAs are scheduled regularly.
AMA with the CEO, DRI = EBA to CEO. AMA with the CEO, AMA Frequency = Monthly. AMA with the CEO, Alternate Hosts = N/A. AMA with the CEO, Scheduling DRI = EBA to CEO |
| distance_method: | <=> |

## Query 5
What's the best pizza in town?
| Property | Value
| :--- | :---
| rank: | None
| top_score: | 0.08124157525548803 |
| content: | None |
| distance_method: | <=> |





