# WEC 2026 Intelligence SIG Recs

Solutions, notebooks, and documentation for the WEC 2026 Intelligence SIG recruitment tasks across **three mandatory tracks** and **one optional causal inference track**.

## Tracks & Repository Structure

| Track | Folder | Description |
|-------|--------|-------------|
| **Recommender Systems** | [`recommender-systems-cf-to-dlrm/`](recommender-systems-cf-to-dlrm/README.md) | Collaborative filtering, Neural CTR modeling, and DLRM-style ranking on tabular ad impression data. |
| **Grounded Dialogue Generation** | [`seq2seq-grounded-dialogue-generation/`](seq2seq-grounded-dialogue-generation/README.md) | From-scratch encoder-decoder + attention sequence-to-sequence models progressing to document-grounded Hinglish dialogue generation. |
| **Multimodal Product Matching** | [`shopee-product-matching/`](shopee-product-matching/README.md) | Dataset exploration (`Part_A`), text-based (`Part_B`), image-based (`Part_C`), and multimodal (`Final`) product matching. |
| **Causal Inference (Optional)** | [`casual_inference/`](casual_inference/README.md) | Naive ATE, propensity-score adjustment, overlap checks, and causal forest ITE estimation on IHDP. |

## Setup

### Prerequisites

- Python 3.10+ (recommended)

### Install Dependencies

```bash
pip install -r requirements.txt
```

For the causal inference track specifically, see [`casual_inference/requirements.txt`](casual_inference/requirements.txt):

```bash
pip install -r casual_inference/requirements.txt
```

## Notes

- Raw datasets (e.g., IHDP, Shopee Product Matching, Criteo/CTR datasets) are intentionally excluded from version control. See each track's README for dataset acquisition and layout details.
- Each folder contains its own approach documentation, code, and submission notes.
