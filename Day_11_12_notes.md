# Days 11–12 Quick Reference Notes: Contrastive Losses, Temperature, Hard Negatives & Collapse

*Concise 5-minute engineering reference sheet covering core equations, scaling tricks, and important questions.*

---

## 1. Contrastive Loss Functions Cheat Table

| Loss Function | Formula | Pros & Production Role | Limitations |
| :--- | :--- | :--- | :--- |
| **Triplet Loss** | $\max(0, \; d(A, P) - d(A, N) + m)$ | Intuitive margin control (`Easy`, `Semi-Hard`, `Hard`). | 1 negative at a time; easy triplets yield **`0.0` gradient**. |
| **InfoNCE / NT-Xent** | $-\log \frac{\exp(\text{sim}(q, p^+)/\tau)}{\exp(\text{sim}(q, p^+)/\tau) + \sum \exp(\text{sim}(q, n_j^-)/\tau)}$ | Smooth non-zero gradients; maximizes lower bound on Mutual Information $\log(K+1) - \mathcal{L}$. | Needs large negative count $K$ for strong uniformity. |
| **MNR Loss (In-Batch)** | InfoNCE over matrix $S = (Q \cdot P^T)/\tau$ (`targets = arange(B)`) | Reuses $(B-1)$ other batch positives as **free negatives** + concatenates explicit hard negatives. | Large $B$ causes VRAM OOM $\rightarrow$ solved via **GradCache** & **Cross-GPU `all_gather`**. |

---

## 2. Temperature Scaling ($\tau$) & Hard-Negative Mining Rules

* **Standard Value:** **$\tau = 0.05$** (equivalent to multiplying cosine similarity by `scale = 20.0`).
* **Why $\tau$ Controls Hardness Automatically:** Gradient pushing away negative $n_j^-$ scales with $P(n_j^-) / \tau$.
  * **$\tau$ Too High (`1.0`):** Softmax stays blurry; easy negatives steal ~20% of gradient weight.
  * **$\tau$ Sweet Spot (`0.05`):** Easy negatives drop to `0.00%`; ~100% of repulsive gradient focuses cleanly on hard negatives.
  * **$\tau$ Too Low (`0.005`):** Vanishing gradients on correctly ranked pairs + **exploding gradients** on any single False Negative!
* **Positive-Aware Hard Negative Mining (`NV-Retriever`):**  
  Never mine naive Top-K from BM25 (up to ~70% are unlabeled **False Negatives**!). Score both positive ($s^+$) and candidates ($s^-$) with a strong Teacher model and enforce a dynamic ceiling:
  * **`TopK-PercPos`:** Drop any candidate where $s^- > 0.95 \times s^+$.
  * **`TopK-MarginPos`:** Drop any candidate where $s^- > s^+ - m$ (e.g., $m = 0.05$).

---

## 3. Representation Collapse Diagnostics & Defenses

| Failure Mode | Visual Mental Model | Diagnostic Metric | Production Fix |
| :--- | :--- | :--- | :--- |
| **Complete Collapse** | Every text maps to 1 identical point. | **Uniformity $\to 0.0$** | Add negatives; lower learning rate; check L2-normalization. |
| **Anisotropy** | All vectors huddle inside a narrow $30^\circ$ cone. | High avg pairwise cosine (`>0.75`) | Contrastive MNR training with large batch size + $\tau = 0.05$. |
| **Dimensional Collapse** | 768D vectors lie on a flat 50D pancake. | **SVD Effective Rank $\ll D$** | Mix diverse in-batch negatives with hard negatives; remove False Negatives. |

* **Healthy Targets:** **Alignment** $\mathbb{E}[\|q - p^+\|_2^2] \to \text{low}$, **Uniformity** $\log \mathbb{E}[e^{-2\|x-y\|_2^2}] \to \text{strongly negative}$ (e.g., `-3.5` to `-4.0`), **Effective Rank** $\to$ high fraction of $D$.

---

## 4. Important Questions (Mechanics & Systems Deep-Dive)

**Q1: Why does InfoNCE / MNR Loss require dividing cosine similarities by a small temperature like $\tau = 0.05$ instead of leaving $\tau = 1.0$?**  
*Cosine similarity is bounded in $[-1, +1]$. At $\tau = 1.0$, even a well-separated pair ($s^+ = 0.80, s^- = 0.10$) yields flat Softmax probabilities where easy negatives still claim over 20% of the probability mass—wasting gradient updates on easy examples and preventing loss from converging near zero. Dividing by $\tau = 0.05$ (`scale = 20x`) sharpens the logits to `[16.0, 2.0]`, driving easy-negative probabilities to zero so almost 100% of the gradient concentrates on separating hard negatives.*

**Q2: How does GradCache (`CachedMultipleNegativesRankingLoss`) allow training with an effective batch size of 4,096 on a single GPU that normally OOMs at batch size 64?**  
*VRAM OOM happens because backpropagation must store every intermediate Transformer layer activation for all 4,096 sequences simultaneously. GradCache splits the step into two passes: (1) Run the encoder under `torch.no_grad()` in micro-batches of 64 to collect only the final vectors ($[4096, d]$, taking just ~12 MB), compute the giant $4096 \times 4096$ InfoNCE matrix, and backprop only to those vectors to cache their gradients $\partial \mathcal{L} / \partial v_i$. (2) Re-run the encoder in micro-batches of 64 with gradients enabled and pass the cached gradients into `.backward()`. It yields exact batch-4096 math at batch-64 memory.*

**Q3: You mined Top-5 hard negatives using BM25 and your validation retrieval metrics suddenly dropped by 8%. What happened and how do you fix it?**  
*You injected **False Negatives**—passages that actually answer the query accurately (via paraphrases or duplicate sections) but were not labeled as the positive. Pushing true semantic equivalents apart with small $\tau = 0.05$ creates massive contradictory gradients that corrupt the embedding space. Fix it with **Positive-Aware Mining (`TopK-PercPos`)**: score the query against both its positive ($s^+$) and candidate negatives ($s^-$) using a strong teacher encoder or cross-encoder, discard any candidate with $s^- > 0.95 \times s^+$, and mine only from the verified safe zone below the ceiling.*

**Q4: Why is mixing explicit mined hard negatives WITH diverse in-batch random negatives better than training purely on hard negatives?**  
*Hard negatives only optimize **local decision boundaries** (separating very similar passages). Training exclusively on hard negatives without diverse random in-batch negatives starves the global repulsive force across the rest of the hypersphere, causing **Dimensional Collapse** (low SVD effective rank) and degraded out-of-domain generalization. Combining explicit hard negatives with large in-batch random negatives optimizes **Alignment** locally and **Uniformity** globally at the same time.*

**Q5: In multi-GPU Distributed Data Parallel (DDP) training, why does simply scaling from 1 GPU to 8 GPUs often fail to improve MNR loss unless you modify the loss function?**  
*By default in DDP, each GPU runs `MultipleNegativesRankingLoss` independently on its own local shard of size $B_{\text{local}}$ (e.g., 64), meaning each query still only sees `63` negatives rather than `511`. You must implement **Cross-GPU Embedding Gathering (`dist.all_gather`)**—keeping the gradient graph attached to the current GPU's slice while gathering detached embeddings from the other 7 GPUs—so every query computes InfoNCE against the full global batch of `512` passages.*
