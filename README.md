# SentimentScope: IMDB Sentiment Analysis with Transformers

CineScope / Udacity project that trains a transformer **from scratch** to classify IMDB movie reviews as positive or negative.

## Results

- Best validation accuracy: **80.48%**
- Test accuracy: **77.62%** (requirement: >75%)

## Submission contents

- `SentimentScope.ipynb` — completed project notebook with outputs
- `sentiment_scope_checkpoint.pt` — trained model checkpoint
- `requirements.txt` — Python dependencies

The IMDB dataset is **not** included (too large for submission).

## Setup

```bash
git clone https://github.com/lA12-coder/SeintmentScope-ML-Project.git
cd SeintmentScope-ML-Project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# CPU-only PyTorch example:
# pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
```

Place `aclImdb_v1.tar.gz` next to the notebook (from [Stanford IMDB](https://ai.stanford.edu/~amaas/data/sentiment/) or the [Udacity starter](https://github.com/udacity/cd13905-transformers-project-starter)), then open `SentimentScope.ipynb` and run all cells.

## Load the checkpoint

```python
import torch

ckpt = torch.load("sentiment_scope_checkpoint.pt", map_location="cpu")
print(ckpt["val_accuracy"], ckpt["epoch"])
# Rebuild DemoGPT with ckpt["config"], then model.load_state_dict(ckpt["model_state_dict"])
```
