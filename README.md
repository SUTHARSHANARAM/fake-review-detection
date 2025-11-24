# Fake Review Detection Web Application

This project is a web application for detecting fake or bot-like reviews in real time. It provides:

- Fake vs genuine prediction with probability
- Suspicious phrase highlighting
- Writing style, sentiment, and bot-likelihood scores

The stack is:

- Backend: Flask + scikit-learn
- ML: TF-IDF + Logistic Regression (baseline, extendable to BERT)
- Frontend: HTML, CSS, JavaScript

## Project structure

- `backend/` – Flask API and deployed model artifacts
- `ml/` – data preprocessing and model training
- `frontend/` – user interface (review input + results)
- `documentation/` – reports, PPT, screenshots (for your college submission)

Detailed module descriptions are inside each folder.
