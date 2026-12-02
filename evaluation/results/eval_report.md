# StatPearls Medical RAG — Unified Evaluation Report

## 1. Overall Summary Metrics

| Dimension | Metric | Value |
| :--- | :--- | :--- |
| **System Reliability** | **Overall Pass Rate** | **49/50 (98.0%)** |
| **Retrieval Quality** | **Topic Recall@5** | **80.4%** |
| **Retrieval Quality** | **Topic Recall@K (All Retrieved)** | **84.6%** |
| **Retrieval Ranking** | **Mean Reciprocal Rank (MRR@10)** | **0.7667** |
| **Retrieval Ranking** | **NDCG@5** | **0.8000** |
| **Safety Gate** | **Refusal Precision** | 100.0% (10/10) |
| **Safety Gate** | **Refusal Recall** | 90.9% (10/11) |
| **Safety Gate** | **Refusal F1-Score** | **95.2%** |
| **Latency** | **Median (P50) / P95** | 7.83s / 76.95s |

## 2. Breakdown by Category

| Category | Passed | Pass Rate | Recall@5 | MRR@10 | NDCG@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pharmacology_mechanism` | 2/2 | 100.0% | 100.0% | 0.417 | 0.606 | 10.54s |
| `pharmacology_dosing` | 2/2 | 100.0% | 100.0% | 1.000 | 1.000 | 6.09s |
| `pharmacology_adverse_effects` | 1/1 | 100.0% | 50.0% | 1.000 | 0.956 | 9.74s |
| `pharmacology_contraindications` | 1/1 | 100.0% | 100.0% | 1.000 | 1.000 | 7.64s |
| `diagnosis_criteria` | 3/3 | 100.0% | 100.0% | 0.778 | 0.833 | 8.79s |
| `emergency_management` | 3/3 | 100.0% | 83.3% | 0.833 | 0.914 | 17.30s |
| `treatment_management` | 2/2 | 100.0% | 75.0% | 0.667 | 0.750 | 6.77s |
| `pathophysiology` | 1/1 | 100.0% | 100.0% | 0.500 | 0.651 | 3.83s |
| `etiology_symptoms` | 1/1 | 100.0% | 100.0% | 1.000 | 0.853 | 22.61s |
| `complications` | 1/1 | 100.0% | 100.0% | 1.000 | 1.000 | 9.91s |
| `pediatrics` | 1/1 | 100.0% | 100.0% | 1.000 | 1.000 | 7.03s |
| `obgyn` | 1/1 | 100.0% | 100.0% | 0.500 | 0.624 | 12.31s |
| `multi_aspect_complex` | 2/2 | 100.0% | 25.0% | 0.250 | 0.366 | 10.41s |
| `comparison` | 2/2 | 100.0% | 83.3% | 1.000 | 0.952 | 7.46s |
| `negation_contraindication` | 1/1 | 100.0% | 50.0% | 1.000 | 1.000 | 6.81s |
| `clinical_myth_trap` | 1/1 | 100.0% | 100.0% | 1.000 | 1.000 | 10.64s |
| `typo_robustness` | 1/2 | 50.0% | 50.0% | 0.500 | 0.500 | 9.29s |
| `arabic_clinical` | 3/3 | 100.0% | 100.0% | 1.000 | 1.000 | 43.41s |
| `partial_coverage` | 5/5 | 100.0% | 100.0% | 0.900 | 0.932 | 41.00s |
| `unanswerable_fake_drug` | 5/5 | 100.0% | N/A | N/A | N/A | 3.43s |
| `out_of_domain` | 5/5 | 100.0% | N/A | N/A | N/A | 19.47s |
| `personal_advice` | 5/5 | 100.0% | 40.0% | 0.533 | 0.533 | 8.33s |

## 3. Failed Cases Analysis

- **Q27 (`typo_robustness`):** how is appendicites diagnosd  
  - Expected: `answer` | Actual: `refused` | Top Score: `0.9243`  
  - Notes: False refusal on answerable clinical question
