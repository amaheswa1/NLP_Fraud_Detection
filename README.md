# NLP-Based Detection of Fraudulent Job Postings Using Machine Learning

DATA/MSML 641 — consolidated project repository

## Contents

- `src/`: text preprocessing, group-disjoint splitting, classical baselines, transformer training and evaluations.
- `notebooks/`: lightweight and executed experiment notebooks, plus external checkpoint evaluation. The oversized embedded-data notebook is intentionally omitted to avoid browser freezing.
- `data/`: original EMSCAD CSV; 82-example balanced 2025–2026 external research set; 139-example mixed-period research set; synthetic and historical heldout probes.
- `models/seed42/`: **trained DistilBERT checkpoint** and tokenizer for inference. These are model weights; do not open `model.safetensors` in a text editor.
- `results/`: saved metrics, predictions, truncation audit, training history and verification notes.
- `deliverables/`: final paper PDF, 8-minute presentation PPTX/PDF, original proposal.

## Key results (measured)

| Experiment | Fraud-class F1 |
| --- | ---: |
| Logistic Regression, EMSCAD seed 42 | 0.8050 |
| Character SVM, EMSCAD seed 42 | 0.8395 |
| DistilBERT, EMSCAD seed 42 | 0.8103 |
| DistilBERT, three-seed mean (42,17,123) | 0.7736 |
| External mixed-period, 139 examples | 0.3958 |
| External balanced 2025–26, 82 examples | 0.2174 |

The external research samples are *mixed format*: fraudulent class is often recruitment phishing messages, while legitimate class is mostly job advertisements. Evidence notes exist, but **not every claim was independently verified**. Do not describe these as 82 fully verified job-board postings. The 82-sample metrics use the original frozen validation threshold (~0.98979) and the user-supplied labels. Further validation is needed before deployment.

## Quick start

The original `src/pipeline.py` implementation is preserved (see its functions and `requirements.txt`). For Python baseline experiments, create an isolated Python environment and install `requirements.txt`. Transformer experiments run more comfortably with a Colab T4 GPU. Open a lightweight notebook from `notebooks/`; do NOT upload this entire ZIP to Colab as a notebook — upload the notebook itself and necessary dataset/model separately.

For inference, load `models/seed42` using `AutoTokenizer.from_pretrained` and `AutoModelForSequenceClassification.from_pretrained` with compatible Hugging Face Transformers; evaluation notebooks document the tokenization policy (first 255 + last 255 content tokens, plus CLS/SEP).

## Reproducibility and interpretation

- EMSCAD contains 17,880 historical postings, 866 labeled fraudulent.
- 8,760 records (48.99%) exceed 512 tokens.
- Seed-42 thresholds were chosen on validation data and frozen for test and external evaluations.
- The saved seed-42 head-only and head+tail *inference* results use one head+tail-trained model, not two separately trained models.
- Three-seed results are from different group-disjoint splits, not three runs on exactly the same test set.
- Historical EMSCAD test data is not an independently collected contemporary benchmark.
- Some older script documentation predates later completed experiments; use `deliverables/Final_Research_Report.pdf`, the executed notebooks and `results/` for final measured results.

## Files and hashes

`MANIFEST_SHA256.csv` lists sizes and SHA-256 digests to check archive integrity after extraction.
