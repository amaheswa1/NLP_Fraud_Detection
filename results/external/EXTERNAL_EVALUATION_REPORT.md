# External Evaluation of Fraudulent Job-Posting Detector

Evaluation date: 2026-12-21 (America/New_York).

## Reproducibility

Used the actual seed-42 `model.safetensors`, `config.json`, original `vocab.txt`, tokenizer files, and a fixed validation-selected fraud threshold of 0.9897906184196472. We implemented equivalent CPU inference in PyTorch without downloading external packages and validated it against 40 previously saved holdout predictions. The predictions agreed 40/40; mean absolute probability difference was 2.68e-8.

## Measured metrics

| Cohort | n | fraud | legitimate | Precision | Recall | F1 | PR-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| All external | 139 | 77 | 62 | 1.000 | 0.247 | 0.396 | 0.943 | 62 / 0 / 58 / 19 |
| Dated 2025–26 | 70 | 9 | 61 | 1.000 | 0.111 | 0.200 | 0.518 | 61 / 0 / 8 / 1 |
| 2026 through Dec 21 | 64 | 4 | 60 | 0.000 | 0.000 | 0.000 | 0.205 | 60 / 0 / 4 / 0 |

These confidence intervals are based on stratified bootstrap resampling and condition on the dataset labels. With only four positive cases in the 2026 subset, its F1 estimate is extremely unstable.

## Verification of reported fraud labels

All 77 positive records cite university information-security scam/phishing archives: 42 University of Victoria Phish Bowl records and 35 Boston University Phish Bowl entries. Seven records were individually cross-checked to their corresponding published descriptions: the 2026 BU entries dated March 4, May 12, May 21, May 28; the UVic entries dated August 12, October 29, and December 8, 2025. The remaining records have institutional source attribution but were not each independently cross-checked in this review. A university security archive classification is strong external evidence but not a legal adjudication of fraud. Legitimate examples cite official employment websites or reputable boards, but a matching domain alone does not establish that all 62 individual listings were live and authenticated at evaluation time.

## Date restrictions

The input contains 61 dated legitimate records from 2026, 4 fraud records from 2026, 5 from 2025, and 68 fraud records from 2020–2024. One legitimate record has no verifiable publication date. One 2026 legitimate record is dated December 22, which is after this report date; it is excluded from the strict through-Dec-21 2026 cohort. The 2025–2026 cohort includes this future-dated listing in order to mirror calendar-year filtering; interpret that broader cohort with caution.

## Interpretation

The original test threshold of 0.98979 was applied without external retuning. Fraud precision is high while recall is low at the threshold, even though PR-AUC on the mixed-period dataset is high. This suggests calibration/threshold transport and domain shift problems, not a definitive judgment on modern job-board fraud. Many positive texts are phishing emails or recruitment SMS messages, whereas the legitimate examples are full job postings, causing severe class-format confounding. No balanced, fully contemporary 50–100-document benchmark has been established from these files.

## Grounded references

- University of Victoria, Phish Bowl: https://onlineacademiccommunity.uvic.ca/phishbowl/2025/12/08/indeed-hiring-text-message-scams/
- University of Victoria, Phish Bowl: https://onlineacademiccommunity.uvic.ca/phishbowl/2025/10/29/flexible-work-opportunity/
- University of Victoria, Phish Bowl: https://onlineacademiccommunity.uvic.ca/phishbowl/2025/08/12/job-recruitment-text-messages/
- Boston University Phish Bowl: https://www.bu.edu/tech/support/information-security/bus-phish-bowl/

## Required further evidence for a fully verified contemporary benchmark

Confirm a sufficient number of distinct 2026 full advertisements, including independently substantiated fraudulent job *postings* rather than only phishing texts; document each URL, date, and verification evidence; then evaluate with the identical frozen threshold. Do not reclassify older messages as recent or claim that each case has been checked if it has not.