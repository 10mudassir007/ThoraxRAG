# Chest X-Ray Similar-Case Retrieval: Full Project Plan

## 1. Problem statement

A junior doctor, resident, or radiology trainee looks at a chest X-ray and wants to see **prior cases that look similar, along with their written radiology reports**. This is how trainees actually learn, and it's a common second-opinion workflow. Today it means manual search in PACS or textbooks.

**What this system does:** takes a query (an X-ray image, a text description, or both) and returns the top-k most similar prior cases, each with its image, its report, and its findings labels.

**What it does not do:** diagnose. It retrieves and cites. Any LLM layer only summarizes what the retrieved reports say, with citations, and never states a diagnosis of its own.

**Why it's not a tutorial project:**

- The data is imbalanced and noisy (most studies are normal).
- "Similar" has no ground truth, so you have to design the evaluation yourself.
- Image-only, text-only, and fusion retrieval behave differently, and you have to show it with numbers.

---

## 2. Scope and constraints

| Item | Decision |
|---|---|
| Compute | CPU only. No local GPU needed |
| Dataset size | About 4k reports, 7k images (IU X-Ray). Optional extension with ROCOv2 subsample |
| Vector DB | Qdrant (local Docker or Qdrant Cloud free tier) |
| Embeddings | BiomedCLIP (image and text) on CPU |
| LLM (optional) | Hosted API (Gemini or similar) for grounded summaries only |
| UI | Gradio or Streamlit, deployed on Hugging Face Spaces (CPU) |
| Timeline | 7 days to a solid v1 |

---

## 3. Datasets

### Primary: IU X-Ray (Open-i, NLM)

- About 3.9k radiology reports with about 7.4k chest X-ray images (frontal and lateral views per study).
- Reports have sections (comparison, indication, findings, impression) and MeSH-style tags in the XML.
- Download: NLM Open-i collection (`NLMCXR_png.tgz` and `NLMCXR_reports.tgz`), or the Kaggle mirror. Verify the current links and terms of use before you start.
- Why this one: open access, no credentialing wait, small enough for CPU, and reports are paired with images.

### Optional extension: ROCOv2

- Radiology images with captions and concept labels across modalities.
- Use only a chest-related subsample if you want more volume. It is a different distribution (captions, not full reports), so keep it as a separate experiment, not mixed into the main index.

### Not used

- MIMIC-CXR and CheXpert: better and bigger, but credentialing or access friction. Mention as future work.

---

## 4. Labels and the evaluation design (do this before building anything)

This section decides whether the project is credible.

### 4.1 Build the labels

1. Parse each report XML into: `uid`, `findings`, `impression`, `indication`, `mesh_tags`, image file names, view type (frontal or lateral).
2. Build a **finding label set** per study using:
   - MeSH tags (primary source), and
   - a simple rule-based, negation-aware extractor over findings and impression for a fixed list of about 10 to 14 findings (cardiomegaly, effusion, opacity, pneumonia-like consolidation, atelectasis, pneumothorax, nodule, edema, etc.).
3. Mark studies with no abnormal finding as `normal`.
4. Manually spot-check about 50 studies to estimate label noise, and report that number in the README.

### 4.2 Define "relevant" (write it down and freeze it)

A retrieved case is a **hit** for a query if it shares **at least one non-normal finding** with the query. Normal queries only count normal results as hits.

Also report a stricter variant: Jaccard overlap of the finding sets at or above a threshold (for example 0.5).

### 4.3 Splits

- **Split by patient or study, never by image.** The frontal and lateral images of one study must be on the same side of the split.
- Hold out about 200 to 300 query studies (stratified so rare findings are present). The rest is the index.
- The query is never in the index. Leakage here will inflate every result.

### 4.4 Metrics

- Recall@k and Precision@k for k in {1, 5, 10}.
- nDCG@k with graded relevance (Jaccard).
- mAP.
- **Per-finding breakdown**, especially rare findings. Aggregate numbers will be dominated by normal cases and will look better than the system really is.
- **Normal-collapse check:** report what fraction of top-10 results are normal for abnormal queries.

### 4.5 Be upfront about the limits

Label overlap is a **proxy** for clinical similarity, not clinical relevance. Say this in the README and the writeup. It's honest, and reviewers will respect it more than an inflated claim.

---

## 5. System architecture

```
                     +-----------------------+
 Query image  ---->  |  BiomedCLIP image enc |----+
                     +-----------------------+    |
                                                  v
                                         +-----------------+     +------------------+
                                         |  Fusion / search | --> |  Top-k cases     |
                                         +-----------------+     |  image + report  |
 Query text   ---->  +-----------------------+    ^              |  + labels        |
 (optional)          |  BiomedCLIP text enc  |----+              +------------------+
                     +-----------------------+                            |
                                                                          v
                                                          +-------------------------------+
                                                          | Optional grounded summarizer  |
                                                          | (cites retrieved reports only)|
                                                          +-------------------------------+
```

### Index design (Qdrant)

One collection with **named vectors** per point (one point per study or per image):

- `image` vector (BiomedCLIP image embedding)
- `text` vector (BiomedCLIP text embedding of the findings and impression)
- Payload: `uid`, `view`, `findings_text`, `impression_text`, `labels[]`, `mesh[]`, `image_path`

Use cosine distance. For about 7k points, exact search is fine, so no index tuning is needed.

### Retrieval modes to implement

1. **Image to image:** query image embedding against the `image` vector.
2. **Image to report (cross-modal):** query image embedding against the `text` vector.
3. **Text to image and text to report:** for typed queries like "right lower lobe opacity with small effusion".
4. **Fusion:** combine scores, either weighted sum of normalized similarities or reciprocal rank fusion. Tune the weight on a validation split, not the test queries.
5. **View-aware handling:** match frontal to frontal for image-to-image search, otherwise the lateral/frontal difference dominates the embedding.

---

## 6. Baselines and ablations (your main result)

| # | System | Purpose |
|---|---|---|
| B0 | Random retrieval | Floor |
| B1 | Always return normal cases | Shows how misleading aggregate metrics are |
| B2 | Generic CLIP (image to image) | Does domain pretraining matter? |
| B3 | BiomedCLIP image to image | Core baseline |
| B4 | BiomedCLIP image to report text | Cross-modal |
| B5 | Text-only retrieval (BM25 or text embedding over reports) | Does the image add anything? |
| B6 | **Fusion** (image + text) | Main system |
| B7 | Fusion + view matching | Effect of view handling |

**The claim to prove:** fusion (B6/B7) beats image-only (B3) on **rare findings**, not just overall. If it doesn't, report that honestly. That's still a result.

Optional improvement: light CPU fine-tuning of a projection head (a small linear layer on frozen BiomedCLIP features) with a contrastive loss on image-report pairs. This is cheap on CPU because the backbone stays frozen. Only attempt it after the baselines are done.

---

## 7. Optional grounded summary layer

Only after retrieval is evaluated.

- Input: top-5 retrieved reports.
- Output: a short summary of what those cases report, with each statement tied to a case ID.
- Prompt rules: use only the provided reports, no diagnosis, no treatment advice, say "insufficient evidence" when the cases disagree.
- Evaluate with a small manual check: for 30 queries, verify that every claim in the summary is supported by a cited report. Report the faithfulness rate.

If time is short, skip this. Retrieval with cited reports is the core deliverable.

---

## 8. Repository structure

```
xray-retrieval/
├── README.md
├── pyproject.toml / requirements.txt
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/                # downloaded archives (gitignored)
│   └── processed/          # parsed.parquet, splits.json, labels.parquet
├── src/
│   ├── data/
│   │   ├── download.py
│   │   ├── parse_reports.py      # XML -> dataframe
│   │   ├── labeler.py            # MeSH + negation-aware rules
│   │   └── split.py              # patient/study-level, stratified
│   ├── embed/
│   │   ├── biomedclip.py         # load model, batch embed images/text
│   │   └── run_embed.py          # caches embeddings to .npy
│   ├── index/
│   │   └── qdrant_index.py       # create collection, upsert, search
│   ├── retrieve/
│   │   ├── modes.py              # i2i, i2t, t2i, fusion
│   │   └── fusion.py
│   ├── eval/
│   │   ├── metrics.py            # recall@k, precision@k, ndcg, map
│   │   ├── run_eval.py           # all baselines and ablations
│   │   └── report.py             # tables, per-finding plots
│   ├── llm/
│   │   └── grounded_summary.py   # optional
│   └── app/
│       └── app.py                # Gradio UI
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_error_analysis.ipynb
└── results/
    ├── tables/
    └── figures/
```

---

## 9. Implementation sketches

### Embedding with BiomedCLIP (CPU)

```python
import torch, open_clip
from PIL import Image

MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL)
tokenizer = open_clip.get_tokenizer(MODEL)
model.eval()

@torch.no_grad()
def embed_images(paths, batch=32):
    out = []
    for i in range(0, len(paths), batch):
        imgs = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i+batch]])
        f = model.encode_image(imgs)
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def embed_texts(texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        tok = tokenizer(texts[i:i+batch], context_length=256)
        f = model.encode_text(tok)
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    return torch.cat(out).numpy()
```

Cache everything to `.npy` once. Never re-embed during evaluation.

### Metrics

```python
def recall_at_k(retrieved_labels, query_labels, k):
    """1 if any of top-k shares a finding with the query (or all-normal match)."""
    for lab in retrieved_labels[:k]:
        if is_hit(lab, query_labels):
            return 1.0
    return 0.0

def precision_at_k(retrieved_labels, query_labels, k):
    return sum(is_hit(l, query_labels) for l in retrieved_labels[:k]) / k

def is_hit(cand, query):
    q_abn, c_abn = set(query) - {"normal"}, set(cand) - {"normal"}
    if not q_abn:                 # normal query
        return not c_abn
    return len(q_abn & c_abn) > 0
```

### Reciprocal rank fusion

```python
def rrf(rank_lists, k=60):
    scores = {}
    for ranks in rank_lists:
        for r, doc in enumerate(ranks):
            scores[doc] = scores.get(doc, 0) + 1.0 / (k + r + 1)
    return sorted(scores, key=scores.get, reverse=True)
```

---

## 10. Seven-day schedule

| Day | Goal | Done when |
|---|---|---|
| 1 | Download data, parse XML, EDA | `parsed.parquet` exists, label distribution plotted |
| 2 | Labeler, spot-check 50 studies, study-level split | `labels.parquet` and `splits.json` frozen |
| 3 | Embed all images and report texts, load into Qdrant | Embeddings cached, collection queryable |
| 4 | Implement retrieval modes, eval harness, run B0 to B5 | Baseline table with per-finding metrics |
| 5 | Fusion, view handling, tune weights on validation, run B6 and B7 | Ablation table, main claim tested |
| 6 | Error analysis, Gradio app, optional grounded summary | App runs locally, 20 failure cases categorized |
| 7 | README, figures, deploy to HF Spaces, demo recording | Public demo plus writeup |

Freeze the labels and eval protocol on day 2. Changing them later invalidates every number you've produced.

---

## 11. Risks and how to handle them

| Risk | Impact | Mitigation |
|---|---|---|
| Normal cases dominate | Inflated metrics | Per-finding metrics, normal-collapse check, baseline B1 |
| Noisy MeSH labels | Eval is unreliable | Combine with rule-based extraction, spot-check, report noise rate |
| Query leaks into index | Inflated metrics | Study-level split, assert no overlap in code |
| Frontal and lateral confusion | Poor image retrieval | View classification from metadata, match same view |
| Small rare-class counts | High-variance numbers | Report counts, use bootstrap confidence intervals |
| LLM summary hallucinates | Unsafe output | Ground in retrieved text only, cite case IDs, measure faithfulness, or skip it |
| Looks like a diagnostic tool | Misuse and credibility | Clear disclaimer: research and education, not a medical device |

---

## 12. Deliverables checklist

- [ ] Reproducible repo with one-command pipeline (`make data`, `make embed`, `make eval`)
- [ ] Frozen label set and split files committed
- [ ] Baseline and ablation tables, with per-finding breakdown and confidence intervals
- [ ] Error analysis (20+ failure cases, categorized)
- [ ] Demo app on Hugging Face Spaces (CPU)
- [ ] README that states the proxy-evaluation limitation and the not-a-medical-device disclaimer
- [ ] Short writeup (2 to 3 pages) with the main result: does fusion beat image-only on rare findings?

---

## 13. Stretch goals (only after v1 is solid)

1. Train a small projection head on frozen features with a contrastive image-report loss (CPU-feasible).
2. Add ROCOv2 chest subsample as a second corpus and test cross-dataset retrieval.
3. Add a re-ranker over the top-50 using report text.
4. Evaluate on a second label source (a different labeler) to show conclusions don't depend on one labeling method.
5. Move toward MIMIC-CXR once access is approved, and rerun the same eval protocol.

---

## 14. What would make this stand out

- The eval protocol is rigorous and honest about being a proxy.
- The main claim is a falsifiable comparison (fusion vs image-only on rare findings), reported even if it fails.
- Every output shows its source report, so a clinician can verify instead of trust.
