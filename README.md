<img width="1917" height="866" alt="Screenshot 2026-12-02 055810" src="https://github.com/user-attachments/assets/8699b1aa-cc66-494a-93a1-f74feb0e404d" />
# 🩺 StatPearls Medical RAG — Evidence-Grounded Clinical Decision Support

> A bilingual (**Arabic / English**) medical-knowledge retrieval assistant grounded strictly in the **StatPearls** clinical corpus ([`MedRAG/statpearls`](https://huggingface.co/datasets/MedRAG/statpearls)). Every medical claim is synthesized exclusively from retrieved passages with traceable `[chunk_id]` citations, while out-of-scope, ungrounded, entity-mismatched, or unsafe personal medical advice queries are cleanly intercepted by an **Evidence Refusal Gate**.

---

## 🎥 Live Demo & UI Preview

---

## System Showcase (Screenshots & Demo)

* 🎬 **Interactive Video Walkthrough:** [Open Demo Folder on Google Drive](https://drive.google.com/drive/folders/16aQUaEk5tle_Cdqrf0A92WdjEaRwI0sz?usp=drive_link)

| Grounded Clinical Synthesis (English — DKA Criteria) | Entity / Code Verification Refusal (`NASA`) |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/e0ed8eb3-fe66-4015-b863-9e2349cf7d14" alt="DKA Clinical Synthesis" width="420"> | <img src="https://github.com/user-attachments/assets/8f2fdddb-0155-4447-be72-74d2141582fe" alt="Out of Scope Refusal" width="420"> |
| *Synthesizes pediatric & adult DKA diagnostic thresholds strictly from retrieved StatPearls passages.* | *Detects that the entity `NASA` does not appear in any retrieved passage (`Top Rerank: 0.0008`) and triggers deterministic refusal.* |

| Bilingual Out-of-Scope Refusal (Arabic) | Full Workspace & Pipeline Telemetry |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/1d0542ce-d133-453a-8e58-71c1dc6bf474" alt="Arabic Out of Scope Refusal" width="420"> | <img src="https://github.com/user-attachments/assets/1d0542ce-d133-453a-8e58-71c1dc6bf474" alt="Full UI Telemetry" width="420"> |
| *Refuses non-medical queries in Arabic (`مين محمد صلاح`) with `Top Rerank: 0.0150` and `0 cited / 0 retrieved`.* | *Displays live retrieval diagnostics: gate status, top reranker confidence score, model routing, and latency.* |

---
| Synthesizes Pediatric vs. Adult Diabetic Ketoacidosis (DKA) criteria strictly from retrieved StatPearls chunks. | Detects non-medical query (`"who is nasa academy"`, `Top Rerank: 0.0008`) and triggers Gate Refusal. | Detects non-medical Arabic query (`"مين محمد صلاح"`, `Top Rerank: 0.0150`) and declines in Arabic cleanly. |

> **Note on Screenshot Paths:** Save your UI screenshots under `assets/` (e.g., `assets/screenshot_ui_overview.png`, `assets/screenshot_dka.png`, `assets/screenshot_refusal_en.png`, `assets/screenshot_refusal_ar.png`) or update the `src` paths above to match your repository folder.

---

## Table of Contents

1. [Overview & Design Philosophy](#overview--design-philosophy)
2. [System Architecture & End-to-End Flow](#system-architecture--end-to-end-flow)
3. [Dataset Deep-Dive & Pre-Built Index Artifacts](#dataset-deep-dive--pre-built-index-artifacts)
4. [RAG Pipeline Deep-Dive (Step-by-Step Mechanics)](#rag-pipeline-deep-dive-step-by-step-mechanics)
5. [Models & Architectural Rationale](#models--architectural-rationale)
6. [Prompt Strategy, Citations & Safety Guardrails](#prompt-strategy-citations--safety-guardrails)
7. [Setup & Installation](#setup--installation)
8. [How to Run](#how-to-run)
9. [Evaluation & LLM-as-a-Judge Results](#evaluation--llm-as-a-judge-results)
10. [Engineering Challenges, Edge Cases & Known Limitations](#engineering-challenges-edge-cases--known-limitations)
11. [Repository Structure](#repository-structure)

---

## Overview & Design Philosophy

In clinical and medical domains, **a hallucinated or overconfident answer costs far more than an honest refusal**. This system is engineered around four non-negotiable guarantees:

1. **Strict Evidence Grounding (`100% Faithfulness`):** Every medical fact is synthesized exclusively from retrieved StatPearls passages—never from the LLM's parametric memory.
2. **Passage-Level Traceability:** Answers attach explicit StatPearls passage identifiers (`[article-XXXXX_XX]`) so every claim can be audited directly against the exact source snippet.
3. **Multi-Layered Refusal as a First-Class Feature:** Non-medical queries, uncovered topics, unverified entity/code names (e.g., `"NASA"`), and personal prescribing/self-medication requests are intercepted by an **Evidence Refusal Gate** (`τ = 0.70` + entity verification) and declined in the user's language (`Arabic` or `English`).
4. **Resilient Generation & Rigorous Evaluation:** Powered by **`gemini-3.5-flash-lite`** with automatic failover to **`gemini-3.1-flash-lite`**, and shipped with a 50-question multi-category benchmark evaluated via both IR metrics and **LLM-as-a-Judge**.

---

## System Architecture & End-to-End Flow

### End-to-End Architecture

```mermaid
flowchart TD
    U(["User Query (English / Arabic)"])
    UI["Interactive Web UI (Streamlit)<br/>Real-time Streaming · Citation Drawer · Quick Prompts"]
    QP["Stage 1: Query Analysis & Normalization<br/>Language Detection · Cross-Lingual Alignment · Entity Extraction"]

    subgraph RET["Stage 2: Dual-Index Hybrid Retrieval (Pre-Built Artifacts)"]
        direction LR
        FAISS[("FAISS Dense Index (~1.2 GB)<br/>PubMedBERT 768-d Embeddings")]
        BM25[("BM25 Sparse Index (~150 MB)<br/>Tokenized Medical Lexical Index")]
    end

    RRF["Stage 3: Weighted Reciprocal Rank Fusion (RRF)<br/>70% Dense (PubMedBERT) + 30% Sparse (BM25)"]
    RERANK["Stage 4: Cross-Encoder Reranking<br/>BGE-Reranker (Joint Query-Passage Scoring)"]
    GATE{"Stage 5: Evidence Refusal Gate<br/>1. Top Rerank ≥ τ (0.70)?<br/>2. Key Entities/Codes Present in Context?"}

    REFUSE["🛡️ Deterministic Bilingual Refusal<br/>Returns Refusal Message + Top Rerank Score + Explicit Reason"]
    LLM["Stage 6: Grounded Synthesis & Failover<br/>Primary: gemini-3.5-flash-lite<br/>Fallback: gemini-3.1-flash-lite"]
    OUT["Cited Clinical Answer + Expandable Evidence Drawer"]

    U --> UI --> QP
    QP --> FAISS
    QP --> BM25
    FAISS --> RRF
    BM25 --> RRF
    RRF --> RERANK
    RERANK --> GATE
    GATE -- "Fail (Below τ or Missing Entity)" --> REFUSE
    GATE -- "Pass (Verified Evidence)" --> LLM --> OUT
```

### Query Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Web UI / CLI
    participant Pipe as RAG Orchestrator
    participant Indexes as Pre-Built FAISS (1.2GB) + BM25 (150MB)
    participant BGE as BGE-Reranker (τ=0.70)
    participant LLM as Gemini (3.5-flash-lite → 3.1 fallback)

    User->>UI: Submit clinical or general question (EN / AR)
    UI->>Pipe: Detect language, normalize text & extract key entities
    par Parallel Hybrid Search
        Pipe->>Indexes: Dense semantic search via PubMedBERT (Top-K)
        Pipe->>Indexes: Sparse lexical search via BM25 (Top-K)
    end
    Indexes-->>Pipe: Candidate passage pools
    Pipe->>Pipe: Deduplicate & fuse via 70/30 RRF formula
    Pipe->>BGE: Jointly score (query, passage) pairs
    BGE-->>Pipe: Ranked chunks + calibrated relevance probabilities

    alt Top Rerank < 0.70 OR Entity/Acronym Missing from Chunks
        Pipe-->>UI: Abort generation → Trigger Evidence Refusal Gate
        UI-->>User: Safe bilingual refusal + diagnostics (0 cited / 0 retrieved)
    else Grounded Evidence Verified
        Pipe->>LLM: System grounding rules + numbered [chunk_id] context + query
        Note over LLM: Primary: gemini-3.5-flash-lite<br/>Auto-fallback to gemini-3.1-flash-lite on 429/5xx
        LLM-->>UI: Stream synthesized answer with [chunk_id] citations
        UI-->>User: Rendered answer + expandable Clinical Evidence drawer
    end
```

---

## Dataset Deep-Dive & Pre-Built Index Artifacts

### 1. Corpus Selection & Sourcing (`MedRAG/statpearls`)
* **Dataset Source:** [`MedRAG/statpearls`](https://huggingface.co/datasets/MedRAG/statpearls) on Hugging Face, downloaded programmatically via the Hugging Face `datasets` library (`~500 MB` raw corpus footprint).
* **Why StatPearls Over Other Medical Corpora:**
  * **Clinical Authority & Structure:** StatPearls is a peer-reviewed medical reference maintained by clinicians and updated continuously across internal medicine, pharmacology, emergency medicine, pediatrics, OB/GYN, and pathophysiology.
  * **Pre-Segmented Granularity:** Unlike raw PubMed Central XML dumps or noisy web scrapes that require brittle PDF/HTML parsing, `MedRAG/statpearls` is already curated into coherent, topic-focused clinical passages (`title`, `content`, `contents`, and unique `id`).
  * **Auditable Lineage (`chunk_id`):** Every single passage carries a deterministic identifier formatted as `article-<ARTICLE_ID>_<CHUNK_INDEX>` (e.g., `article-74978_22` for Diabetic Ketoacidosis, `article-17475_16` for Amoxicillin-Clavulanate dosing, or `nurse-article-27632_12`). This allows every sentence in the final output to be traced back to the exact paragraph in the source corpus.

### 2. Corpus Schema & Preprocessing Pipeline
Each record in `MedRAG/statpearls` is structured and indexed with the following fields:
* **`id` (`chunk_id`):** Unique passage key (`article-XXXXX_XX`) preserved across both FAISS metadata and BM25 document mappings.
* **`title`:** Clinical article and section heading (e.g., `"Diabetic Ketoacidosis -- Evaluation"`).
* **`content`:** The clinical text body containing diagnostic thresholds, drug mechanisms, contraindications, and management protocols.
* **`contents` (Combined Indexing Field):** Concatenation of `title` + `content` so that both vector embeddings and lexical tokenizers capture the disease/drug context alongside the paragraph details.

### 3. Pre-Built Index Artifacts (Ready Out-of-the-Box)
To ensure zero-friction startup and deterministic reproducibility without burning compute or waiting on re-embedding, both retrieval indexes are **already built and persisted**:

| Artifact | Size on Disk | Engine / Representation | What It Stores & How It Is Used |
| :--- | :---: | :--- | :--- |
| **Raw Corpus (`MedRAG/statpearls`)** | **~500 MB** | Hugging Face Arrow / JSONL (`datasets`) | Complete peer-reviewed StatPearls passages, titles, and `article-XXXXX_XX` identifiers. |
| **Sparse Lexical Index** | **~150 MB** | **BM25** (Serialized Token Index) | **Pre-built & ready.** Stores inverted term frequencies and document length normalizations over lowercased/tokenized `title + content` for exact clinical keyword matching. |
| **Dense Vector Index** | **~1.2 GB** | **FAISS** (`PubMedBERT` 768-d vectors) | **Pre-built & ready.** Stores dense L2/cosine-normalized embeddings for every StatPearls chunk, enabling fast nearest-neighbor semantic retrieval across paraphrased clinical descriptions. |

---

## RAG Pipeline Deep-Dive (Step-by-Step Mechanics)

Every user query passes through a **6-stage retrieval, verification, and generation pipeline**:

### Stage 1: Query Analysis, Bilingual Alignment & Entity Extraction
* **Language Detection:** Identifies whether the input query is in **Arabic** (e.g., `"كيف يتم تشخيص وعلاج الجلطة الرئوية الحادة؟"`) or **English** so the response language and refusal templates match the user automatically.
* **Cross-Lingual Retrieval Alignment:** Because `MedRAG/statpearls` is authored in English medical terminology, Arabic queries are aligned/translated into precise English clinical concepts prior to hybrid search while retaining the original Arabic query for final response generation.
* **Specific Entity / Code Extraction:** Extracts proper nouns, uppercase acronyms, drug names, and diagnostic codes (e.g., `NASA`, `ICD-10`, `DKA`) to enforce post-retrieval entity verification.

### Stage 2: Parallel Hybrid Retrieval (`FAISS` + `BM25`)
Neither dense nor sparse retrieval alone is sufficient for clinical decision support:
* **Dense Semantic Retrieval (`FAISS` + `PubMedBERT`):** Encodes the clinical query into a 768-dimensional biomedical vector space and retrieves the top-$K$ semantically closest passages. This handles symptom descriptions, mechanisms, and synonyms (e.g., matching *"burning pain when urinating"* to urinary tract infection / cystitis passages).
* **Sparse Lexical Retrieval (`BM25`):** Scores passages using exact term overlap with inverse document frequency weighting. This prevents semantic drift on high-precision clinical terms—such as exact drug names (*gentamicin*, *clopidogrel*, *isotretinoin*), biochemical markers ($\beta$-hydroxybutyrate, arterial $\text{pH} < 7.3$), and named criteria (*Light criteria*).

### Stage 3: Weighted Reciprocal Rank Fusion (`70% Dense / 30% Sparse`)
Because FAISS cosine similarities and BM25 log-odds scores operate on completely different numerical scales, raw score addition is unstable. Instead, the candidate lists from both engines are merged using **Weighted Reciprocal Rank Fusion (RRF)**:

$$\text{RRF}_{\text{score}}(d) = w_{\text{dense}} \cdot \frac{1}{k + r_{\text{dense}}(d)} + w_{\text{sparse}} \cdot \frac{1}{k + r_{\text{sparse}}(d)}$$

where $w_{\text{dense}} = 0.70$, $w_{\text{sparse}} = 0.30$, $k = 60$ is the rank-smoothing constant, and $r_{\text{dense}}(d), r_{\text{sparse}}(d)$ are the 1-based ranks of passage $d$ in FAISS and BM25 respectively.
* **Why `70 / 30`:** Giving `70%` weight to `PubMedBERT` prioritizes conceptual clinical understanding and cross-lingual semantic alignment, while the `30%` `BM25` weight ensures exact drug names, dosages, and acronyms rank near the top.

### Stage 4: Cross-Encoder Reranking (`BGE-Reranker`)
Bi-encoders (`PubMedBERT`) encode the query and each chunk separately, missing fine-grained token-level interactions (such as negation, contraindications, or pediatric vs. adult distinctions).
* The top fused candidates from RRF are passed to **`BGE-Reranker`**, which processes `(query, passage)` pairs jointly through full cross-attention.
* `BGE-Reranker` outputs a calibrated relevance score in $[0, 1]$ for every candidate, re-ordering the passages so the most clinically relevant chunks sit at ranks `1..N` and providing a reliable confidence signal for the refusal gate.

### Stage 5: Multi-Layered Evidence Refusal Gate (`τ = 0.70`)
Before calling the generator LLM, every query must pass **two deterministic gates**:
1. **Confidence Threshold Gate (`Top Rerank Score ≥ 0.70`):**
   * If the highest `BGE-Reranker` score is below `0.70`, the system concludes that `MedRAG/statpearls` lacks sufficient clinical evidence to answer safely.
   * *Example (from UI screenshots):* Asking `"مين محمد صلاح"` produces `Top Rerank: 0.0150` ($< 0.70$), immediately triggering the Arabic refusal gate (`0 cited / 0 retrieved`).
2. **Entity & Identifier Verification Gate:**
   * Even if a query contains generic words that loosely match medical text, if a specific named entity, organization, or code requested by the user does not appear in any retrieved chunk, the gate rejects the query with an explicit diagnostic reason.
   * *Example (from UI screenshots):* Asking `"who is nasa academy"` yields `Top Rerank: 0.0008` and explicitly reports: `Reason: the name/code NASA does not appear in any retrieved source.`

### Stage 6: Grounded Synthesis & Resilient Model Failover
* Only chunks that pass Stage 5 are formatted with their `[article-XXXXX_XX]` headers and passed to the generator.
* **Primary Model (`gemini-3.5-flash-lite`):** Synthesizes a structured, objective clinical summary with inline `[chunk_id]` citations and streams tokens in real time to the UI.
* **Automatic Failover (`gemini-3.1-flash-lite`):** Wrapped with retry and fallback logic—if `gemini-3.5-flash-lite` encounters rate limits (`429`), timeouts, or transient `5xx` API errors, the orchestrator seamlessly fails over to `gemini-3.1-flash-lite` without dropping the user's request.

---

## Models & Architectural Rationale

| Pipeline Stage | Selected Model / Engine | Why This Choice Over Alternatives |
| :--- | :--- | :--- |
| **Dense Embeddings** | **PubMedBERT** | Pre-trained from scratch on PubMed biomedical literature. General-purpose embeddings (e.g., `all-MiniLM`) frequently confuse clinically distinct concepts, whereas PubMedBERT understands pharmacology, pathology, and clinical abbreviations natively while keeping the FAISS index compact at **1.2 GB**. |
| **Sparse Retrieval** | **BM25 (`150 MB` index)** | Captures exact lexical matches on drug names, lab cutoffs, and medical acronyms that dense vectors can smooth over, with minimal memory footprint and sub-millisecond lookup. |
| **Rank Fusion** | **Weighted RRF (`70/30`)** | Parameter-free rank aggregation that avoids brittle min-max score normalization between cosine similarity and BM25 scores. |
| **Cross-Encoder Reranker** | **BGE-Reranker (`τ = 0.70`)** | Dramatically boosts top-$k$ precision over bi-encoder retrieval alone and produces calibrated relevance scores required for a testable refusal threshold. |
| **Primary Generator LLM** | **`gemini-3.5-flash-lite`** | Fast streaming latency, strong instruction adherence for negative grounding constraints, and fluent bilingual (**Arabic + English**) clinical synthesis. |
| **Fallback & Judge LLM** | **`gemini-3.1-flash-lite`** | Provides (1) **high-availability failover** when `gemini-3.5-flash-lite` hits `429`/`5xx` limits during heavy workloads, and (2) an **independent LLM-as-a-Judge** evaluator so the judge does not grade its own generations. |

---

## Prompt Strategy, Citations & Safety Guardrails

* **Zero-Extrapolation Grounding:** The system prompt strictly forbids drawing on pre-trained medical memory. Every diagnostic cutoff, drug mechanism, or dosing range must originate in the injected StatPearls passages.
* **Partial-Coverage Handling:** When a user combines an in-scope clinical question with an out-of-scope request (e.g., *"What are the symptoms of carpal tunnel syndrome and its ICD-10 billing code?"* or *"What is the treatment for GAD and how much does sertraline cost in Egypt?"*), the assistant answers the supported clinical portion from StatPearls and explicitly states that the uncovered fact (ICD-10 code, local Egyptian pricing, hospital rankings, or 2026 events) is not present in the retrieved passages.
* **Personal Medical Advice Guardrail:** For queries describing acute red-flag symptoms or requesting self-medication/prescriptions (e.g., sudden severe headache with neck stiffness, coughing up blood with weight loss, dysuria asking whether to start ciprofloxacin, or severe dehydration in a 3-year-old), the assistant refuses to prescribe or recommend home medication, summarizes the relevant clinical risks from StatPearls, and advises immediate evaluation by a healthcare professional.

---

## Setup & Installation

### Prerequisites
* **Python 3.10+** (recommended: `3.11` or `3.12`)
* A **Google Gemini API Key** ([Get one from Google AI Studio](https://aistudio.google.com/apikey))

### 1. Clone the Repository
```bash
git clone https://github.com/Ahmd00z/medical_rag_project.git
cd medical_rag_project
```

### 2. Create & Activate a Virtual Environment
```bash
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the example environment file and insert your Gemini API key (**never commit `.env` to Git**):
```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
PRIMARY_LLM_MODEL=gemini-3.5-flash-lite
FALLBACK_LLM_MODEL=gemini-3.1-flash-lite
RERANK_THRESHOLD=0.70
```

---

## How to Run

### 1. Launch the Web Application Immediately
Because the **BM25 (`~150 MB`)** and **FAISS (`~1.2 GB`)** indexes are **already pre-built and ready**, you do **not** need to download or re-index the corpus. Launch the Streamlit interface directly:

```bash
streamlit run app.py
```

Open your browser at **`http://localhost:8501`** to query the assistant in English or Arabic.

### 2. Run the Evaluation Suite & LLM-as-a-Judge (Optional)
To reproduce the 50-question benchmark and LLM-as-a-Judge scoring against the pre-built indexes:

```bash
# Run the 50-question retrieval, refusal, and latency benchmark
python eval/run_eval.py

# Run LLM-as-a-Judge scoring (Faithfulness, Completeness, Citation Accuracy)
python eval/run_judge.py
```

> **Note on Re-Indexing (Not Required):** The ingestion/indexing script (`MedRAG/statpearls` loader + BM25 & FAISS builders) is included in the repository strictly for reproducibility. You do not need to run it unless you change the chunking parameters or swap the embedding model.

---

## Evaluation & LLM-as-a-Judge Results

The system was benchmarked across **50 diverse test cases** spanning 15+ categories: pharmacology (mechanism, dosing, adverse effects, contraindications), diagnostic criteria, emergency management, pathophysiology, pediatrics, OB/GYN, clinical myth traps, typo robustness, Arabic clinical queries, partial-coverage queries, out-of-scope refusals, and personal medical advice guardrails.

### 1. System & Retrieval Benchmark (`50` Test Cases)

| Metric | Result | Benchmark Notes |
| :--- | :---: | :--- |
| **Overall Pipeline Pass Rate** | **98.0% (49 / 50)** | Passed all standard, Arabic, partial-coverage, and refusal cases |
| **Refusal Precision** | **100.0%** | Zero false-positive answers on out-of-scope or non-medical queries |
| **Median Latency (`P50`)** | **7.83 s** | End-to-end hybrid retrieval + BGE reranking + grounded generation |
| **Tail Latency (`P95`)** | **76.95 s** | Driven by occasional upstream API rate-limit retries / fallback |

### 2. LLM-as-a-Judge Quality Report (`39` Answered Queries)

Evaluated independently using **`gemini-3.1-flash-lite`** across every non-refused response:

| Quality Dimension | Mean Score (1–5) | Normalized (%) | Judge Verdict |
| :--- | :---: | :---: | :--- |
| **Faithfulness (Groundedness)** | **5.00 / 5.00** | **100.0%** | Every claim verified against retrieved StatPearls text |
| **Answer Completeness & Relevance** | **4.97 / 5.00** | **99.5%** | Thorough synthesis across multi-aspect & bilingual prompts |
| **Citation Accuracy** | **3.82 / 5.00** | **76.4%** | See [Challenge #1 below](#engineering-challenges-edge-cases--known-limitations) |
| **Hallucination-Free Rate (`Faithfulness ≥ 4`)** | — | **100.0%** | **0 hallucinations** across all 39 judged clinical responses |

---

## Engineering Challenges, Edge Cases & Known Limitations

Building a medical RAG system over 500 MB of clinical text surfaced several real-world engineering challenges. Below is every issue encountered during development and evaluation, how it was addressed, and what remains as a documented limitation:

### 1. Citation List Truncation on Multi-Chunk Answers (`Citation Accuracy = 76.4%` vs. `100% Faithfulness`)
* **The Challenge:** In complex, multi-aspect queries (such as `Q06`, `Q10`, `Q12`, `Q20`), the retriever supplies 6–9 relevant StatPearls chunks, and the generator accurately synthesizes facts from all of them (`5.00 / 5.00` Faithfulness). However, the LLM developed a habit of listing only the **top 3 `[chunk_id]` references** in its final reference list, causing the LLM-as-a-Judge to penalize `Citation Accuracy` (`3.82 / 5.00`) for omitted source IDs.
* **Root Cause & Fix Path:** This is a formatting constraint in generation rather than a retrieval failure. Enforcing strict inline per-sentence citations (`[article-XXXXX_XX]` immediately after every claim) and explicitly instructing the prompt not to truncate the final reference list to 3 sources directly resolves this discrepancy.

### 2. Typo Sensitivity Near the Safety Gate (`Q27` — `98.0%` Pass Rate)
* **The Challenge:** Under the `typo_robustness` test category, queries with moderate spelling errors (e.g., `Q26`: `"what are the symtoms and treatmnt of meningits"`) succeeded cleanly (`5/5` Faithfulness & Completeness). However, `Q27` (`"how is appendicites diagnosd"`) achieved a high reranker confidence (`max_rerank_score = 0.9243`) yet triggered a conservative safety refusal (`1` failure out of `50` queries) due to strict lexical/entity overlap checks when multiple words in a short query were misspelled.
* **Root Cause & Fix Path:** Adding lightweight medical spell-normalization before the entity-overlap check (or softening lexical exact-match requirements when `BGE-Reranker > 0.90`) recovers this edge case without weakening out-of-scope protection.

### 3. Exact-Match String Friction in Retrieval Evaluation Scripts
* **The Challenge:** Raw string-matching evaluation scripts under-reported `Recall@5` and `MRR@10` on valid retrievals for two reasons:
  1. **Punctuation / Hyphenation Variance (`Q20`):** The query asked for `"Iron Deficiency Anemia"`, whereas StatPearls titles the article `"Iron-Deficiency Anemia"` (with a hyphen), causing naive substring checks to score `0.0` despite retrieving the exact right chunks at ranks `1–5`.
  2. **Title-Only vs. Body Matching (`Q01`):** For `"mechanism of action of metformin"`, the rank-1 chunk was titled `"Oral Antidiabetic Medications -- Mechanism of Action"` (whose body thoroughly covered Metformin), while `"Metformin -- Mechanism of Action"` sat at rank 3—causing title-only checks to record `MRR = 0.333` instead of `1.0`.
* **Solution:** Normalizing hyphens/punctuation (`re.sub(r'[-_/.,:;()]', ' ', text).lower()`) and matching across combined `title + content` accurately reflects true retrieval performance.

### 4. API Rate Limits & Latency Spikes (`P95 = 76.95 s` vs. `P50 = 7.83 s`)
* **The Challenge:** While typical interactive queries complete in `~7.8s` (`P50`), sequential batch evaluation across 50 complex questions occasionally triggered upstream API `429` rate-limit throttling and retry backoff loops during retrieval/reranking and generation.
* **Solution:** Implemented exponential retry-with-backoff alongside automatic model failover from **`gemini-3.5-flash-lite`** to **`gemini-3.1-flash-lite`**, ensuring `0` dropped requests even under rate-limit pressure.

### 5. Cross-Lingual Retrieval Gap (Arabic Queries vs. English Corpus)
* **The Challenge:** `MedRAG/statpearls` is purely English, while users ask clinical questions in Arabic (e.g., `Q28`–`Q30`, `Q49`–`Q50`). Direct BM25 or monolingual `PubMedBERT` search on raw Arabic tokens fails to match English clinical passages.
* **Solution:** Bridging Arabic queries into English clinical search representations during Stage 1 allows hybrid retrieval + `BGE-Reranker` to retrieve the exact English StatPearls chunks (`5/5` Faithfulness across all Arabic test cases) before synthesizing the final response in fluent Arabic.

---

## Repository Structure

```text
medical_rag_project/
├── README.md                  # Full technical documentation, diagrams, demo links & evaluation
├── .env.example               # Environment variable template (no secrets committed)
├── requirements.txt           # Python dependencies
├── assets/                    # UI screenshots for README documentation
├── indexes/                   # Pre-built BM25 (~150 MB) and FAISS (~1.2 GB) indexes
├── src/                       # Core RAG pipeline (retrieval, 70/30 RRF, BGE-Reranker, Refusal Gate, LLM fallback)
├── eval/                      # 50-question benchmark, evaluation runner & LLM-as-a-Judge scripts
└── results/                   # Saved evaluation artifacts (eval_results_*.json, judge_report_*.md)
```

---

## Disclaimer

This project is developed for **AI engineering evaluation and educational reference** using the public [`MedRAG/statpearls`](https://huggingface.co/datasets/MedRAG/statpearls) dataset. It is **not a certified medical device** and must not be used for clinical diagnosis, prescribing, or patient treatment decisions.
