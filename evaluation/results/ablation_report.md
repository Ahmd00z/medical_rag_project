# Retrieval Architecture Ablation Study (StatPearls 391K Chunks)

**Evaluated Queries:** 30 English Clinical Queries | **Hardware:** `CUDA`

| Retrieval Configuration | Topic Recall@5 | Topic Recall@10 | MRR@10 | NDCG@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Sparse Only (BM25)** | 78.9% | 83.9% | 0.7104 | 0.7402 | 54.6 ms |
| **2. Dense Only (PubMedBERT)** | 77.8% | 84.4% | 0.8159 | 0.8227 | 661.1 ms |
| **3. Hybrid RRF (70/30)** | 79.4% | 86.1% | 0.8319 | 0.8412 | 438.8 ms |
| **4. Full Stack (Hybrid + Title Boost + BGE-Reranker)** | 84.4% | 86.1% | 0.8278 | 0.8606 | 1611.8 ms |
