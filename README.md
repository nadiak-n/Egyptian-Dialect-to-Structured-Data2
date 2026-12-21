# Egyptian Dialect-to-Structured-Data

An NLP project that converts informal Egyptian Arabic text into clean, structured JSON data for booking, ordering, inquiries, cancellations, and modifications.

## Example

**Input:** عايز أحجز تذكرة من القاهرة لإسكندرية بكرة الساعة سبعة الصبح لشخصين.

**Illustrative output:**
```json
{
  "intent": "Booking",
  "service": "Transportation",
  "passengers": 2,
  "origin": "Cairo",
  "destination": "Alexandria",
  "date": "Tomorrow",
  "time": "07:00"
}
```
Relative dates should be resolved using the input date during slot filling.

## Project Pipeline

Text Input → Preprocessing & Normalization → Intent + NER → Slot Filling & Context → Data Validation → JSON → Frontend

## Supported Intents and Domains

- Intents: Booking, Order, Cancellation, Modification, Inquiry.
- Domains: Transportation, Accommodation, Food, Shopping, Healthcare, Appointments.

## Team Responsibilities

### 1. Data Engineering & Annotation — نادية
- Collect Egyptian Arabic text across domains and intents.
- Clean text and fields, annotate intent labels and NER BIO tags.
- Review augmentation, class imbalance, and dataset quality.
- Prepare train, validation, and test splits.

**Deliverables:** `dataset.csv`, `prepare_dataset.py`

### 2. Egyptian Dialect Processing & Text Normalization — مينا
- Normalize letters, numbers, spelling variants, and unnecessary symbols.
- Build a dictionary of Egyptian expressions and abbreviations.
- Preserve meaning and evaluate preprocessing before and after normalization.

**Deliverables:** `text_preprocessing.py`, `text_normalization.py`, `evaluate_preprocessing.py`

### 3. Intent Classification — هبه
- Build a machine learning baseline and fine-tune MARBERT.
- Compare accuracy, F1-score, and confusion matrices.
- Save the best model and provide a prediction function.

**Deliverables:** `train_intent.py`, `intent_classifier.py`

### 4. Named Entity Recognition (NER) — حماده
- Prepare BIO labels and tokenization, and train an NER model.
- Extract names, services, products, dates, times, durations, prices, quantities, and locations.
- Evaluate precision, recall, and F1-score and provide an extraction function.

**Deliverables:** `train_ner.py`, `ner_model.py`

### 5. Slot Filling & Context Understanding — هند
- Map intent and entities to required fields.
- Normalize numbers, dates, and times; resolve contextual references.
- Detect missing or conflicting information and generate clarification questions.
- Evaluate slot-filling accuracy.

**Deliverables:** `slot_filling.py`, `date_parser.py`, `time_parser.py`

### 6. Structured Data Generation, Backend & System Evaluation — مروان
- Design Pydantic schemas and validate field types and constraints.
- Integrate the pipeline with a FastAPI backend.
- Handle missing fields, low confidence, and errors.
- Run integration and end-to-end tests; measure field accuracy, JSON validity, and latency.

**Deliverables:** `structured_output.py`, `pipeline.py`, `api.py`, `schemas.py`, `requirements.txt`, `evaluate_system.py`, `final_results.csv`

### 7. Frontend & Dashboard — احمد
- Build a Streamlit chat interface and dashboard.
- Connect the backend and display intents, entities, structured fields, and clarification questions.
- Show statistics, export JSON/CSV, and prepare a demo.

**Deliverable:** `app.py`

## Planned Repository Structure

```text
Egyptian-Dialect-to-Structured-Data/
├── data/
│   ├── dataset.csv
│   ├── train_dataset.csv
│   ├── validation_dataset.csv
│   └── test_dataset.csv
├── prepare_dataset.py
├── text_preprocessing.py
├── text_normalization.py
├── evaluate_preprocessing.py
├── train_intent.py
├── intent_classifier.py
├── train_ner.py
├── ner_model.py
├── slot_filling.py
├── date_parser.py
├── time_parser.py
├── structured_output.py
├── pipeline.py
├── api.py
├── schemas.py
├── evaluate_system.py
├── final_results.csv
├── app.py
├── requirements.txt
└── README.md
```

## Setup and Usage

After the modules and dependencies are implemented and available:

```bash
git clone <repository-url>
cd Egyptian-Dialect-to-Structured-Data
pip install -r requirements.txt
```

Refer to each module's instructions for dataset preparation and model training. The intended backend and frontend entry points are:

```bash
uvicorn api:app --reload
streamlit run app.py
```

## Evaluation

- Intent classification: accuracy, F1-score, confusion matrix.
- NER: precision, recall, F1-score.
- Slot filling: field-level accuracy.
- System: JSON validity, field accuracy, response latency.

## Project Status

This README describes the planned architecture and team deliverables. Individual modules, trained models, and evaluation results should be updated as implementation progresses.
