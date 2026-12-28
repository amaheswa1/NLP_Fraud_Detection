# EMSCAD 82-example contemporary evaluation

## Ready-made results
The files `predictions_82.csv` and `metrics_82.json` contain measured inference from the uploaded seed-42 DistilBERT checkpoint (2026-12-21 dataset, 82 records). No model retraining occurred. The decision threshold was frozen at 0.9897906184196472.

## Reproduce in Colab
Open `EMSCAD_Final_82_External_Evaluation.ipynb`. Upload the included CSV and `seed42_finetuned_model.zip` from the separate checkpoint download, when requested. Run all steps. The notebook itself does not embed the 257 MB model, preventing browser freeze.

## Interpret carefully
The 82 records are balanced 41/41 and dated 2025–2026, but are mixed format (fraudulent recruitment messages and legitimate job-board advertisements). Source evidence/labels were provided by the user and have not been fully independently audited. Therefore they do not establish a fully verified, same-format contemporary scam-posting benchmark.

Note: `run_local_eval.py` uses a custom CPU inference implementation previously validated against the saved 40 EMSCAD predictions. The Colab notebook uses Hugging Face directly. Small floating point differences are possible.
