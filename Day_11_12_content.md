# Days 11–12 Complete Technical Study Guide: Contrastive Learning Mechanics, Losses, Hard-Negative Mining, Temperature Scaling & Representation Collapse

**Scope:** Triplet Loss, InfoNCE, Multiple Negatives Ranking (MNR) Loss, GradCache, Temperature Scaling ($\tau$), Positive-Aware Hard-Negative Mining, and Preventing Representation Collapse  
**Prerequisites:** None — every concept, equation, and PyTorch block is built from first principles with everyday analogies and hand-verified numbers.  
**Reading Time:** 60 Minutes (100% self-contained)

---

## The Big Picture: How Does an Embedding Model Actually Learn Meaning?

In Phase 1, we used pretrained Bi-Encoders to turn text chunks into 768-number vectors so that similar meanings landed near each other in vector space. Now we open the hood and ask: **How do you train a neural network from scratch (or fine-tune an encoder) so its vectors actually organize meaning correctly?**

### The Everyday Analogy: Magnets on the Surface of a Globe
Imagine every sentence in the world is a tiny bead placed on the surface of a hollow globe (**the unit hypersphere**, where every vector has length `1.0`). When a model is newly initialized, all the beads are scattered randomly: *"How to fix battery overheating"* might sit right next to *"Chocolate cake recipe"*.

**Contrastive Learning** trains the encoder by acting like a magnetic sorting machine:
1. **Attractive Force (Positives):** Take a **Query** ($q$) and a **Matching Passage** ($p^+$). Pull their two beads **closer together** on the globe so their cosine similarity approaches **`+1.0`**.
2. **Repulsive Force (Negatives):** Take the same **Query** ($q$) and several **Non-Matching Passages** ($n_1^-, n_2^-, \dots$). Push those beads **far apart** from $q$ so their cosine similarity drops toward **`0.0` or `-1.0`**.

```text
BEFORE CONTRASTIVE TRAINING:               AFTER CONTRASTIVE TRAINING:
     [Cake Recipe]                                        [Thermal Spec (+)]
          •                                                       •  ← Pulled Close!
       [Query]                                                 [Query]
          •                                                       •
                 • [Thermal Spec (+)]
                                                (Pushed Far Away!)
                                         [Cake Recipe (-)] •          • [Car Tire (-)]
```

Training a strong production embedding model comes down to mastering **four interconnected mechanics**:
* **Block 1 (Loss Functions):** Triplet Loss $\rightarrow$ InfoNCE $\rightarrow$ Multiple Negatives Ranking (MNR) Loss & GradCache.
* **Block 2 (Temperature Scaling $\tau$):** The hidden "contrast dial" that controls which negatives receive gradient updates.
* **Block 3 (Hard-Negative Mining):** Finding tricky look-alike negatives without poisoning training with *False Negatives*.
* **Block 4 (Representation Collapse):** Preventing all vectors from shrinking into a single point or a flat narrow cone.

---

## Block 1: Contrastive Loss Functions — Triplet vs. InfoNCE vs. MNR Loss (Minutes 0–20)

Every contrastive loss answers the same question: *"Given the current vector distances, how big should the penalty (loss) be, and which direction should we push the weights?"*

---

### 1.1 Loss 1: Triplet Loss — "The Older 1-vs-1 Margin Rule"
**Triplet Loss** looks at just **three items at a time**:
* **Anchor ($A$):** The user query.
* **Positive ($P$):** One correct answer passage.
* **Negative ($N$):** One wrong passage.

Instead of similarity, Triplet Loss uses **distance** (for example, Cosine Distance $d(u, v) = 1 - \cos(u, v)$, where `0.0` means identical and `2.0` means opposite). It sets a safety buffer called the **margin ($m$)** (e.g., $m = 0.20$) and demands: *"The Negative must be at least $m$ farther away from the Anchor than the Positive is!"*

$$\mathcal{L}_{\text{Triplet}} = \max\Big(0, \;\; d(A, P) - d(A, N) + m\Big)$$

#### Step-by-Step Toy Numeric Example (Margin $m = 0.20$)
Suppose the Anchor and Positive are already fairly close: $d(A, P) = \mathbf{0.15}$ (Cosine Sim = `0.85`). Look at what happens with three different types of Negatives:

| Negative Type | Cosine Sim $\cos(A, N)$ | Distance $d(A, N)$ | Plug into Formula: $\max(0, \; 0.15 - d(A, N) + 0.20)$ | Loss & Training Effect |
| :--- | :---: | :---: | :---: | :--- |
| **1. Easy Negative** ("Cake recipe") | `0.10` | `0.90` | $\max(0, \; 0.15 - 0.90 + 0.20) = \max(0, -0.55)$ | **`0.00` (Dead!)** Zero gradient; model learns nothing. |
| **2. Semi-Hard Negative** ("Battery warranty") | `0.75` | `0.25` | $\max(0, \; 0.15 - 0.25 + 0.20) = \max(0, +0.10)$ | **`0.10` (Ideal!)** Negative is farther than Positive, but inside the safety margin. Smooth gradient! |
| **3. Hard Negative** ("Cooling fan at -20C") | `0.92` | `0.08` | $\max(0, \; 0.15 - 0.08 + 0.20) = \max(0, +0.27)$ | **`0.27` (Strong!)** Negative is *closer* than Positive. Huge push/pull update. |

#### Why Production Embedding Models Moved Away from Triplet Loss
1. **Too Many Zero-Loss Triplets:** Halfway through training, 90% of random triplets become Easy Negatives (`loss = 0`), wasting GPU compute.
2. **Only 1 Negative at a Time:** Pushing away just 1 negative at a time leaves the rest of the vector space unorganized.

---

### 1.2 Loss 2: InfoNCE Loss — "The Multiple-Choice Exam"
**InfoNCE (Information Noise-Contrastive Estimation)**—also known as **NT-Xent** (Normalized Temperature-Scaled Cross-Entropy)—replaces the 1-vs-1 Triplet comparison with a **1-vs-$K$ Multiple-Choice Exam**.

Given 1 Query $q$, 1 Positive $p^+$, and **$K$ Negatives** ($n_1^-, n_2^-, \dots, n_K^-$), we compute the cosine similarity between $q$ and every candidate, divide by a small **temperature** $\tau$ (e.g., $\tau = 0.05$), and ask standard **Softmax Cross-Entropy** to assign **100% probability to the true Positive**:

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp\big(\text{sim}(q, p^+) / \tau\big)}{\exp\big(\text{sim}(q, p^+) / \tau\big) + \sum_{j=1}^{K} \exp\big(\text{sim}(q, n_j^-) / \tau\big)}$$

* **Why InfoNCE is Mathematically Superior:**
  1. **Zero Dead Gradients:** Because softmax probabilities never reach exactly `1.0`, every batch provides a smooth, non-zero gradient signal.
  2. **Simultaneous Global Organization:** Pushing against $K = 1,000$ negatives at once forces embeddings to spread cleanly across the entire hypersphere.
  3. **Mutual Information Guarantee:** Minimizing InfoNCE mathematically maximizes a lower bound on the **Mutual Information** $I(Q; P)$ between queries and passages:
     $$I(Q; P) \ge \log(K + 1) - \mathcal{L}_{\text{InfoNCE}}$$
     Notice the $\log(K + 1)$ term: **the larger the number of negatives $K$, the tighter and stronger the theoretical learning bound!**

---

### 1.3 Loss 3: Multiple Negatives Ranking (MNR) Loss — "Free In-Batch Negatives"
Computing embeddings for 1,000 separate negatives for every single query in a batch would require encoding $B \times 1,000$ passages—way too slow!

**Multiple Negatives Ranking (MNR) Loss** is simply **InfoNCE executed over a mini-batch matrix** so that **every other query's positive passage acts as a FREE negative**:

Suppose your batch size is $B = 4$ matching pairs: $(q_1, p_1), (q_2, p_2), (q_3, p_3), (q_4, p_4)$.
1. Encode all 4 queries into matrix $Q \in \mathbb{R}^{4 \times d}$ and all 4 passages into matrix $P \in \mathbb{R}^{4 \times d}$ (only 8 forward passes total!).
2. Multiply them in one GPU matrix multiply: $S = \frac{Q \cdot P^T}{\tau} \in \mathbb{R}^{4 \times 4}$.

```text
Similarity Matrix S = (Q @ P.T) / tau  (Batch Size B = 4):
             p1 (Pos 1)   p2 (Pos 2)   p3 (Pos 3)   p4 (Pos 4)
q1 (Row 0): [  POSITIVE,   Neg (free),  Neg (free),  Neg (free) ]  --> Target Class = 0
q2 (Row 1): [ Neg (free),   POSITIVE,   Neg (free),  Neg (free) ]  --> Target Class = 1
q3 (Row 2): [ Neg (free),  Neg (free),   POSITIVE,   Neg (free) ]  --> Target Class = 2
q4 (Row 3): [ Neg (free),  Neg (free),  Neg (free),   POSITIVE  ]  --> Target Class = 3
```

* **Adding Explicit Hard Negatives to MNR:** If each query also brings $H = 2$ mined hard negatives, we concatenate them onto the right side of the matrix ($P_{\text{all}} \in \mathbb{R}^{(B + B \cdot H) \times d}$). The target labels are **still** just `[0, 1, 2, ..., B-1]` along the diagonal, while every query now contrasts against **$(B - 1)$ free in-batch negatives PLUS $(B \times H)$ hard negatives!**

---

### 1.4 Scaling $B$ Without Running Out of GPU VRAM: GradCache & Cross-GPU `all_gather`
Because InfoNCE thrives on huge negative pools ($B = 2,048$ to $8,192$), two production engineering tricks are standard when training encoders:

1. **Cross-GPU `all_gather` (Multi-GPU DDP):**  
   Suppose you train across 8 GPUs, each holding local batch size $B_{\text{local}} = 64$. If each GPU computes MNR loss locally, each query only sees `63` negatives. By calling `all_gather` across the 8 GPUs (preserving gradients on the local slice), every GPU builds a $512 \times 512$ similarity matrix, giving every query **`511` negatives** for virtually zero extra compute!
2. **GradCache (`CachedMultipleNegativesRankingLoss`):**  
   What if you only have 1 GPU that runs Out-Of-Memory (OOM) above batch size 32, yet you want the mathematical behavior of batch size **2,048**? **GradCache** decouples batch size from GPU memory in 3 steps:
   * **Pass 1 (`torch.no_grad()`):** Encode all 2,048 pairs in tiny chunks of 32 without storing backpropagation activation graphs. Save just the tiny final vectors ($2048 \times 768 \times 4\text{ B} \approx 6\text{ MB}$!).
   * **Loss Step:** Build the giant $2048 \times 2048$ similarity matrix, compute InfoNCE loss, and backpropagate **only** to the vector outputs—saving the embedding gradients $\frac{\partial \mathcal{L}}{\partial v_i}$ (another 6 MB).
   * **Pass 2 (Chunked Backprop):** Re-run the encoder 32 items at a time *with* gradients turned on, and feed each chunk its saved vector gradient (`chunk_vecs.backward(cached_grads)`).
   * **Result:** **100% mathematically identical** to batch size 2,048, using only the VRAM of batch size 32 (at the cost of ~30% extra compute time).

---

## Block 2: Temperature Scaling ($\tau$) — The "Contrast Dial" (Minutes 20–32)

Look back at the InfoNCE formula: we divide every cosine similarity by **temperature $\tau$** (typical value: **$\tau = 0.05$**, which is identical to multiplying by `scale = 20.0`).

### 2.1 Why Is Temperature Mandatory for Cosine Similarity?
Because cosine similarity is trapped in a tiny range between **`-1.0` and `+1.0`**. If you feed raw cosine numbers directly into Softmax ($\tau = 1.0$), the Softmax distribution stays blurry and flat—even if the model gets the answer completely right!

#### Hand-Verified Numeric Walkthrough (1 Query, 1 Positive, 1 Hard Neg, 1 Easy Neg)
Suppose your encoder currently produces these cosine similarities:
* **Positive ($p^+$):** $\text{sim} = \mathbf{0.80}$
* **Hard Negative ($n_1^-$):** $\text{sim} = \mathbf{0.70}$ *(Tricky look-alike!)*
* **Easy Negative ($n_2^-$):** $\text{sim} = \mathbf{0.10}$ *(Unrelated topic)*

Now watch what happens to the Softmax probabilities and InfoNCE loss across **three values of $\tau$**:

| Setting | Scaled Logits ($\text{sim} / \tau$) | Softmax $P(p^+)$ | Softmax $P(n_1^-)$ (Hard) | Softmax $P(n_2^-)$ (Easy) | InfoNCE Loss ($-\ln P(p^+)$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Too High ($\tau = 1.0$)** | `[0.80, 0.70, 0.10]` | `41.64%` | `37.68%` | **`20.68%`** | **`0.8761`** |
| **Sweet Spot ($\tau = 0.05$)** | `[16.0, 14.0, 2.0]` | `88.08%` | **`11.92%`** | **`0.00%`** | **`0.1269`** |
| **Too Low ($\tau = 0.005$)** | `[160, 140, 20]` | `100.00%` | `0.00%` | `0.00%` | **`0.0000`** |

### 2.2 The Mathematical Secret: Small $\tau$ Is an Automatic Hard-Negative Miner
In Softmax Cross-Entropy, the strength of the gradient pushing negative $n_j^-$ away from query $q$ is directly proportional to **its Softmax probability divided by temperature**:
$$\left\Vert{} \frac{\partial \mathcal{L}}{\partial n_j^-} \right\Vert{} \propto \frac{P(n_j^-)}{\tau}$$

Look at the table above through that lens:
1. **When $\tau$ is Too High ($\tau = 1.0$):** The Easy Negative ($n_2^-$, similarity `0.10`) still steals **`20.68%` of the probability mass**! The model wastes effort pushing away unrelated cake recipes instead of separating the tricky hard negative (`0.70`).
2. **When $\tau$ is in the Sweet Spot ($\tau = 0.05$, `scale = 20.0`):** The Easy Negative drops to **`0.00%`**, so **100% of the repulsive gradient concentrates automatically on the Hard Negative (`11.92%`)!**
3. **When $\tau$ is Too Low ($\tau = 0.005$):** Two disasters strike at once:
   * Any correctly ordered pair (`0.80` vs `0.70`) saturates to `100%` probability $\rightarrow$ **Vanishing Gradients** (model stops learning!).
   * If a single mislabeled False Negative scores `0.85` (higher than Positive `0.80`), the `1 / 0.005 = 200x` gradient multiplier causes **Exploding Gradients** and wrecks the embedding space!

> **Production Rule of Thumb:** Start with **$\tau = 0.05$** (`scale = 20.0`) for L2-normalized cosine similarity in text retrieval (or make $\log(1/\tau)$ a **learnable parameter** clamped safely to $\tau \in [0.01, 0.20]$ as in CLIP).

---

## Block 3: Hard-Negative Mining & Solving the False-Negative Trap (Minutes 32–45)

In-batch negatives are great for teaching broad topics (*"Batteries vs. Cooking"*), because 99% of random chunks in a batch are completely unrelated. To teach fine-grained precision (*"Battery charging at -20°C vs. Battery cooling fan at -20°C"*), you must explicitly mine **Hard Negatives**.

### 3.1 The Evolution of Hard-Negative Mining (And the #1 Production Pitfall)

#### Level 1: Naive BM25 Mining
* **How it works:** For each training query $q$, search your corpus with BM25, skip the labeled positive $p^+$, and take the Top-5 highest-scoring BM25 chunks as Hard Negatives.
* **The Fatal Flaw — False Negatives:** Enterprise corpora contain duplicate paragraphs, summaries, and paraphrases. Research (such as RocketQA on MS MARCO) discovered that **up to 70% of top BM25 "hard negatives" are actually valid answers (False Negatives)** that simply weren't annotated in the dataset!
* **What happens when you train on False Negatives:** You are literally ordering your neural network to **violently push apart two identical correct answers**! Loss spikes, recall plateaus, and the model overfits to superficial formatting tricks.

#### Level 2: Dense Retrieval Mining (ANCE / Iterative Self-Mining)
* **How it works:** Periodically encode the corpus with your current encoder (or a pretrained Bi-Encoder) and mine the Top-K nearest vector neighbors as negatives.
* **Limitation:** Better semantic coverage than BM25, but **Naive Top-K still sweeps in tons of False Negatives** sitting right next to the positive!

#### Level 3: Modern Production Standard — Positive-Aware Mining (`NV-Retriever`) & Teacher Denoising
Instead of blindly trusting Top-K ranks, modern embedding pipelines (like **NV-Retriever**) use a **Strong Teacher Model** (e.g., `bge-m3`, `e5-large`, or a Cross-Encoder) to **score both the true positive AND every candidate negative**, using the positive's own score as a dynamic safety ceiling!

```text
Similarity Scale for Query Q (Scored by Strong Teacher Model):

 0.0 ─────────────────────── 0.55 ═══════════════ 0.76 ─────── 0.80 ─── 1.0
     [   Too Easy / Noise   ] [  SAFE HARD NEGS! ] [ DANGER ZONE: Suspected ]
     (Skip — zero gradient)   (MINE THESE!)        [   False Negatives!     ]
                                                    ▲          ▲
                                      Cutoff = 0.95 × s+   True Positive (s+ = 0.80)
```

Two simple, rock-solid filtering formulas:
1. **`TopK-PercPos` (Percentage of Positive Score — Most Popular):**  
   Compute the teacher's score for the true positive ($s^+$). Reject any candidate negative whose score exceeds $95\%$ of $s^+$:
   $$\text{Keep candidate } n^- \text{ only if } \quad s(q, n^-) \le \alpha \cdot s(q, p^+) \quad (\text{typically } \alpha = 0.95)$$
   * *Concrete Example:* If Teacher scores the true positive at $s^+ = 0.80$, the ceiling is $0.95 \times 0.80 = \mathbf{0.76}$. Any candidate scoring `0.78` or `0.83` is **dropped as a suspected False Negative**! From the remaining safe candidates ($\le 0.76$), take the Top-K highest-scoring ones (e.g., `0.75, 0.73, 0.71`).
2. **`TopK-MarginPos` (Fixed Margin Below Positive):**  
   Reject any candidate within an absolute margin $m$ (e.g., $m = 0.05$) of the positive:
   $$\text{Keep candidate } n^- \text{ only if } \quad s(q, n^-) \le s(q, p^+) - m$$

* **Why Positive-Aware Mining Beats Fixed Thresholds:** A hard, technical query might only achieve a positive score of `0.62`, while a simple FAQ query gets `0.92`. A fixed cutoff like `0.75` fails on both; a **positive-aware cutoff adapts automatically to every single query!**

---

## Block 4: Representation Collapse, Anisotropy & How to Diagnose/Prevent Them (Minutes 45–55)

### 4.1 The Three Forms of Representation Collapse (Simple Analogies)
Imagine your 768-dimension embedding space is a **giant 3D ballroom** where every chunk is a guest:

1. **Complete Collapse ("Everyone Standing on One Tile"):**  
   Every single sentence—whether about batteries, pizza, or legal contracts—gets mapped to the **exact same constant vector** (e.g., `[0.1, 0.1, ..., 0.1]`). Cosine similarity between *any* two sentences is `1.00`.
   * *Why it happens:* Training with only positive pairs and no repulsive force (zero negatives), or exploding learning rates.
2. **Anisotropy ("Everyone Huddled in One Narrow Corner"):**  
   Even pretrained encoders (like raw BERT/RoBERTa before contrastive training) map all text into a **tiny 30-degree cone** in one corner of the hypersphere. Unrelated sentences get weirdly high cosine similarities (`0.72` to `0.85`), leaving almost no room to separate subtle nuances.
3. **Dimensional Collapse ("Everyone Squashed onto a Flat Pancake"):**  
   You pay RAM and compute for **768 dimensions**, yet 700 of those dimensions stay constant near zero—meaning all your embeddings actually live inside a flat 60-dimensional subspace!
   * *Why it happens:* Too small a batch size (weak uniformity force), extreme hard-negative-only batches without diverse in-batch negatives, or excessive weight decay.

---

### 4.2 The Two Mathematical Health Metrics: Alignment & Uniformity (Wang & Isola)
Healthy contrastive embeddings must balance **two opposing properties** on the unit hypersphere:

1. **Alignment (Pull Positives Together — Lower is Better, Ideal $\to 0.0$):**  
   Average squared distance between matching query-positive pairs:
   $$\mathcal{L}_{\text{align}} = \mathbb{E}_{(q, p^+)} \Big[ \Vert{} f(q) - f(p^+) \Vert{}_2^2 \Big]$$
2. **Uniformity (Spread All Vectors Evenly Over the Globe — More Negative is Better, e.g., $-3.5$ to $-4.0$):**  
   Measures how evenly all vectors fill the unit hypersphere using a Gaussian potential kernel:
   $$\mathcal{L}_{\text{uniform}} = \log \, \mathbb{E}_{x, y} \Big[ e^{-2 \Vert{} f(x) - f(y) \Vert{}_2^2} \Big]$$
   * *Sanity Check:* If complete collapse occurs ($\Vert{}f(x) - f(y)\Vert{}_2^2 = 0$), then $e^0 = 1$ and $\log(1) = \mathbf{0.0}$ (terrible!). When vectors spread out evenly so average distance squared is $\approx 2.0$, $e^{-4} \approx 0.018$ and $\log(0.018) \approx \mathbf{-4.0}$ (healthy!).

### 4.3 Detecting Dimensional Collapse: SVD Effective Rank
To verify you are actually using all $d = 768$ dimensions (and not sitting on a 50-dim pancake):
1. Center a validation batch of embeddings $Z \in \mathbb{R}^{N \times d}$ by subtracting the mean vector.
2. Compute its **Singular Values** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_d$ using SVD (`torch.linalg.svdvals`).
3. Turn the squared singular values (variances) into probabilities $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ and compute **Effective Rank** (exponential of Shannon entropy):
   $$\text{Effective Rank} = \exp\left( -\sum_{i=1}^{d} p_i \ln p_i \right) \in [1, \; d]$$
   * If all vectors collapsed onto 1 line: **Effective Rank = `1.0`**.
   * If vectors evenly utilize all 768 dimensions: **Effective Rank $\to$ `768.0`**.

### 4.4 Four Production Defenses Against Collapse
1. **Always L2-Normalize + Tune $\tau \approx 0.05$:** Locks vectors onto the unit hypersphere so the encoder cannot cheat by stretching vector norms to shrink loss.
2. **Combine Hard Negatives WITH Large In-Batch Negatives (via GradCache / `all_gather`):** Hard negatives sharpen local decision boundaries, while 1,000+ diverse in-batch random negatives guarantee global **Uniformity** across the hypersphere.
3. **Denoise False Negatives (`TopK-PercPos`):** Prevents contradictory gradients from tearing clusters apart or triggering dimensional collapse.
4. **Monitor Effective Rank & Alignment/Uniformity on Validation Logs:** Catch dimensional collapse on Epoch 1 before spending 40 GPU-hours on a broken run.

---

## Block 5: Complete, Runnable PyTorch Implementations (Minutes 55–60)

This self-contained PyTorch script runs cleanly on CPU or GPU with zero downloads. It implements:
1. **Triplet Margin Loss** (cosine distance).
2. **Production InfoNCE / MNR Loss** supporting both in-batch negatives AND explicit mined hard negatives.
3. **Positive-Aware Hard-Negative Miner (`TopK-PercPos`)** showing false-negative filtering.
4. **Collapse Diagnostic Suite** (Alignment, Uniformity, and SVD Effective Rank).

```python
import math
from typing import Optional, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineTripletLoss(nn.Module):
    """Triplet Margin Loss using Cosine Distance: d(u, v) = 1 - cos(u, v)."""

    def __init__(self, margin: float = 0.20):
        super().__init__()
        self.margin = margin

    def forward(
        self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor
    ) -> torch.Tensor:
        a = F.normalize(anchor, p=2, dim=-1)
        p = F.normalize(positive, p=2, dim=-1)
        n = F.normalize(negative, p=2, dim=-1)

        d_ap = 1.0 - (a * p).sum(dim=-1)  # Cosine distance to positive
        d_an = 1.0 - (a * n).sum(dim=-1)  # Cosine distance to negative
        losses = F.relu(d_ap - d_an + self.margin)
        return losses.mean()


class MultipleNegativesRankingLoss(nn.Module):
    """
    Production InfoNCE / MNR Loss supporting:
    - Free in-batch negatives (B - 1 negatives per query)
    - Optional explicit mined hard negatives (B * H additional negatives per query)
    - Temperature scaling (default tau = 0.05 -> scale = 20.0)
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        assert temperature > 0.0, "Temperature must be strictly positive."
        self.temperature = temperature

    def forward(
        self,
        queries: torch.Tensor,
        positives: torch.Tensor,
        hard_negatives: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries:        Tensor of shape [B, D]
            positives:      Tensor of shape [B, D]
            hard_negatives: Optional tensor of shape [B, H, D] (H mined hard negs per query)
        """
        batch_size, dim = queries.shape

        # 1. L2-normalize all embeddings onto the unit hypersphere
        q_norm = F.normalize(queries, p=2, dim=-1)    # [B, D]
        p_norm = F.normalize(positives, p=2, dim=-1)  # [B, D]

        # 2. Build candidate pool: [B positives | B*H explicit hard negatives]
        if hard_negatives is not None:
            hn_norm = F.normalize(hard_negatives, p=2, dim=-1).reshape(-1, dim)  # [B*H, D]
            all_passages = torch.cat([p_norm, hn_norm], dim=0)                   # [B + B*H, D]
        else:
            all_passages = p_norm                                                # [B, D]

        # 3. Compute temperature-scaled cosine similarity matrix: [B, B + B*H]
        logits = (q_norm @ all_passages.T) / self.temperature

        # 4. Ground truth positive for query i is ALWAYS at column index i!
        labels = torch.arange(batch_size, device=queries.device, dtype=torch.long)

        return F.cross_entropy(logits, labels)


def mine_positive_aware_hard_negatives(
    teacher_pos_score: float,
    candidate_ids_and_scores: List[Tuple[str, float]],
    top_k: int = 3,
    perc_pos_threshold: float = 0.95,
) -> Dict[str, object]:
    """
    Implements NV-Retriever's TopK-PercPos hard-negative mining rule.
    Filters out suspected False Negatives scoring above (perc_pos_threshold * positive_score).
    """
    max_allowed_neg_score = teacher_pos_score * perc_pos_threshold
    suspected_false_negatives = []
    safe_candidates = []

    for doc_id, score in candidate_ids_and_scores:
        if score > max_allowed_neg_score:
            suspected_false_negatives.append((doc_id, score))
        else:
            safe_candidates.append((doc_id, score))

    # Pick the hardest (highest scoring) candidates that stayed safely below the ceiling
    safe_candidates.sort(key=lambda item: item[1], reverse=True)
    return {
        "max_allowed_neg_score": round(max_allowed_neg_score, 4),
        "dropped_false_negatives": suspected_false_negatives,
        "selected_hard_negatives": safe_candidates[:top_k],
    }


@torch.no_grad()
def diagnose_representation_collapse(
    query_vecs: torch.Tensor, pos_vecs: torch.Tensor
) -> Dict[str, float]:
    """
    Computes Wang & Isola's Alignment & Uniformity plus SVD Effective Rank
    to detect Complete Collapse, Anisotropy, and Dimensional Collapse.
    """
    q = F.normalize(query_vecs, p=2, dim=-1)
    p = F.normalize(pos_vecs, p=2, dim=-1)

    # 1. Alignment: Mean squared L2 distance between positive pairs (Lower -> Better, ideal ~ 0)
    alignment = (q - p).norm(p=2, dim=-1).pow(2).mean().item()

    # 2. Uniformity: Log average Gaussian pairwise potential (More negative -> Better spread)
    all_vecs = torch.cat([q, p], dim=0)
    sq_pdist = torch.pdist(all_vecs, p=2).pow(2)
    uniformity = sq_pdist.mul(-2.0).exp().mean().log().item()

    # 3. SVD Effective Rank (Measures dimensional utilization out of total dim D)
    centered = all_vecs - all_vecs.mean(dim=0, keepdim=True)
    singular_vals = torch.linalg.svdvals(centered)
    variances = singular_vals.pow(2)
    probs = variances / (variances.sum() + 1e-12)
    entropy = -(probs * torch.log(probs + 1e-12)).sum()
    effective_rank = math.exp(entropy.item())

    return {
        "alignment_lower_is_better": round(alignment, 4),
        "uniformity_more_negative_is_better": round(uniformity, 4),
        "effective_rank": round(effective_rank, 2),
        "total_dims": int(query_vecs.shape[1]),
    }


# --- Verification Demo (Matches Every Hand Calculation Above!) ---
if __name__ == "__main__":
    # 1. Verify Temperature Scaling Math (sim_pos=0.80, sim_hard=0.70, sim_easy=0.10)
    raw_sims = torch.tensor([[0.80, 0.70, 0.10]])
    target = torch.tensor([0])
    print("InfoNCE Loss @ tau=1.00 (Expected 0.8761):", round(F.cross_entropy(raw_sims / 1.0, target).item(), 4))
    print("InfoNCE Loss @ tau=0.05 (Expected 0.1269):", round(F.cross_entropy(raw_sims / 0.05, target).item(), 4))

    # 2. Verify MNR Loss with Batch=4 and H=2 Explicit Hard Negatives per query
    torch.manual_seed(42)
    mnr = MultipleNegativesRankingLoss(temperature=0.05)
    q_batch = torch.randn(4, 64)
    p_batch = q_batch + 0.1 * torch.randn(4, 64)        # Close positives
    hn_batch = torch.randn(4, 2, 64)                    # 2 hard negatives per query
    print("MNR Loss (B=4, H=2):", round(mnr(q_batch, p_batch, hn_batch).item(), 4))

    # 3. Verify Positive-Aware Hard Negative Mining (TopK-PercPos, pos=0.80, alpha=0.95 -> cutoff 0.76)
    mined = mine_positive_aware_hard_negatives(
        teacher_pos_score=0.80,
        candidate_ids_and_scores=[("D1", 0.82), ("D2", 0.78), ("D3", 0.74), ("D4", 0.69), ("D5", 0.20)],
        top_k=2,
        perc_pos_threshold=0.95,
    )
    print("Positive-Aware Mining Result:", mined)

    # 4. Verify Collapse Diagnostics: Healthy Space vs. Collapsed Narrow Cone
    healthy_stats = diagnose_representation_collapse(q_batch, p_batch)
    # Simulate collapsed cone: add a massive constant vector [10, 10, ...] to every embedding
    collapsed_q = q_batch * 0.05 + torch.ones(1, 64) * 10.0
    collapsed_p = p_batch * 0.05 + torch.ones(1, 64) * 10.0
    collapsed_stats = diagnose_representation_collapse(collapsed_q, collapsed_p)
    print("Healthy Space Stats:  ", healthy_stats)
    print("Collapsed Cone Stats: ", collapsed_stats)
```
