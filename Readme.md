# Vigilant — Online Hate Speech Detection with Kafka

**Vigilant** is a multi-label toxicity classifier trained on a live Kafka stream using strict prequential (test-then-train) evaluation. It supports five text embedding strategies and an 18-model online voting ensemble (3 online learners across 6 toxicity labels).

---

## Project Structure

```text
Vigilant/
├── .gitignore
├── Readme.md
├── Vigilant_Project_Report.pdf
├── tests/                          # Offline unit tests (unittest)
│   ├── test_cli.py
│   ├── test_ensemble.py
│   ├── test_kafka_config_consumer.py
│   ├── test_metrics.py
│   └── test_tfidf.py
└── vigilant/                       # Core application package
    ├── cli.py                      # Offline CLI inference (single-shot & interactive)
    ├── config.py                   # Kafka INI config loader
    ├── consumer.py                 # Kafka consumer & prequential training/evaluation
    ├── evaluate.py                 # Offline stratified train/val/test benchmark
    ├── producer.py                 # CSV-to-Kafka stream producer
    ├── requirements.txt            # Core lightweight CPU dependencies
    ├── requirements-nlp.txt        # Optional NLP dependencies (DistilBERT, E5)
    ├── sample_config.ini           # Kafka configuration template
    ├── embeddings/                 # Text-to-feature embedders
    │   ├── __init__.py
    │   ├── base.py
    │   ├── bow.py
    │   ├── tfidf.py
    │   ├── hashing.py
    │   ├── distilbert_emb.py
    │   └── e5_emb.py
    └── models/                     # Online ensembles & streaming metrics
        ├── __init__.py
        ├── ensemble.py
        ├── ensemble2.py            # Experimental EMA-weighted ensemble (unused)
        └── metrics.py
```

---

## Architecture & Workflows

1. **Streaming Ingestion (`vigilant/producer.py`)**: Reads labeled comment rows using `resolve_train_csv()` and streams JSON messages to the `hate_detection_train` Kafka topic. Dataset resolution checks `VIGILANT_TRAIN_CSV` first, then `train.csv/train.csv`, `train.csv`, and `vigilant/dataset/train.csv`.
2. **Live Kafka Training & Prequential Evaluation (`vigilant/consumer.py`)**:
   - Consumes messages from `hate_detection_train` using the configured consumer `group.id` and explicit offset reset policy.
   - Trains `MultiLabelEnsemble` (3 online learners × 6 labels) in a strict **5-step prequential sequence** per document:
     1. Transform incoming text using the embedder state available *before* this document.
     2. Predict probabilities/labels with the current `MultiLabelEnsemble`.
     3. Evaluate predictions against true labels in `MetricsTracker`.
     4. Update stateful embedder statistics (for `tfidf`, via `partial_fit()`).
     5. Train the ensemble (`learn_one()`) on the exact feature vector generated in step 1.
   - **Rolling & Cumulative Metrics (`vigilant/models/metrics.py`)**: `MetricsTracker` maintains cumulative totals (`accuracy`, `macro_f1`, per-label F1) for `metrics_*.json` and console summaries, alongside a **1,000-sample sliding window** (`window_size=1000`, sampled every 500 examples) for `rolling_*.png` plots.
   - **Artifact Persistence**: Saves the trained ensemble (`saved_models/ensemble_<embedding>.pkl`, including `threshold`, `max_neg_ratio`, and sampling counters) and frozen TF-IDF state (`saved_models/embedder_tfidf.json`).
3. **Offline Benchmark Pipeline (`vigilant/evaluate.py`)**: Brokerless evaluation script that stratifies the full CSV into 70/15/15 train/val/test partitions and compares standalone `Hashing + LogisticRegression` (`HashingLogisticBaseline`) against the `MultiLabelEnsemble` variants on the same splits.
4. **CLI Inference (`vigilant/cli.py`)**: Loads saved `MultiLabelEnsemble` and embedder artifacts from `saved_models/` (freezing TF-IDF so inference never mutates IDF statistics), computes probabilities once per input, and applies the saved or overridden `--threshold` (`0.0` to `1.0`).

---

## Setup

Run all setup commands from the repository root (`Vigilant/`).

### 1. Create and activate a virtual environment (Python 3.10–3.12 recommended)

Unix / macOS (bash/zsh):
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

Install the core lightweight CPU dependencies (`river`, `confluent-kafka`, `numpy`, `matplotlib`):

```bash
uv pip install -r vigilant/requirements.txt
```

*(Optional)* Install heavy NLP dependencies (`torch`, `transformers`, `sentence-transformers`) **only** if you plan to run the `distilbert` or `e5` embedders:

```bash
uv pip install -r vigilant/requirements-nlp.txt
```

### 3. Configure Kafka

Copy the sample config and fill in your Kafka broker details:

Unix / macOS:
```bash
cp vigilant/sample_config.ini vigilant/config.ini
```

Windows (PowerShell):
```powershell
Copy-Item vigilant\sample_config.ini vigilant\config.ini
```

Edit `vigilant/config.ini`:

```ini
[default]
bootstrap.servers=<broker-host>:<port>
security.protocol=SASL_SSL          # or PLAINTEXT for local brokers
sasl.mechanisms=PLAIN
sasl.username=<api-key>
sasl.password=<api-secret>

[consumer]
group.id=hate_detection_group
```

Alternatively, set the `KAFKA_CONFIG_PATH` environment variable to point to a config file at any path:

```bash
# Unix / macOS
export KAFKA_CONFIG_PATH=/path/to/config.ini
```

```powershell
# Windows (PowerShell)
$env:KAFKA_CONFIG_PATH = "C:\path\to\config.ini"
```

---

## Testing

### Unit Tests (Offline, No Kafka Broker Required)

Run the unit test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

These tests verify model and TF-IDF persistence, rolling-window metrics, strict TF-IDF prequential ordering, CLI validation, and mocked Kafka consumer/config behavior without connecting to a live broker.

### Live Kafka Integration Testing

End-to-end streaming requires a running Kafka broker configured in `vigilant/config.ini` (with a valid `bootstrap.servers` and `[consumer] group.id`) and a dataset located via `resolve_train_csv()` (`VIGILANT_TRAIN_CSV`, `train.csv/train.csv`, `train.csv`, or `vigilant/dataset/train.csv`). Run `producer.py` and `consumer.py` as shown below to validate live topic production, consumption, and offset commits.

### Offline Evaluation (Reproducible Stratified Train/Val/Test Benchmark)

Tested environment: **Python 3.12.10**, **River 0.27.0**, **CPU-based evaluation** (Intel Core Ultra 5, 16 GB RAM, no dedicated GPU).

Run the brokerless offline evaluation directly against the CSV resolved by `resolve_train_csv()` (override with `VIGILANT_TRAIN_CSV` if stored elsewhere) using iterative multilabel stratification (`70% / 15% / 15%` across all `159,571` rows, `--seed 42`). Only the training partition is subsampled (`--max-train-rows 6000`) for CPU budget, while validation (`23,936` rows) and test (`23,935` rows) are the **full held-out partitions** with all 6 labels supported (`unsupported_labels: []`):

```bash
python vigilant/evaluate.py --max-train-rows 6000 --seed 42
```

- **Split label support:** Train (`6,000`): `toxic` 575, `severe_toxic` 60, `obscene` 318, `threat` 18, `insult` 296, `identity_hate` 53; Val (`23,936`): 2,294 / 239 / 1,267 / 72 / 1,181 / 211; Test (`23,935`): 2,294 / 239 / 1,268 / 72 / 1,182 / 211.
- **Selected Best Model:** `baseline_hashing_lr_full` (**Hashing + Logistic Regression**, 100% training exposure) achieves **Macro-F1 = `0.3589`**, **Micro-F1 = `0.5201`**, and **Macro AP = `0.3416`** on the full test set.

| Model | Exposure | Macro-F1 (all 6 / supported) | Micro-F1 | Macro AP | Micro-Label Acc | Train Time |
|---|---|---:|---:|---:|---:|---:|
| **`baseline_hashing_lr_full`** | 100% train | **0.3589** / **0.3589** | **0.5201** | **0.3416** | 0.9686 | 470.76s |
| `baseline_hashing_lr_matched` | `max_neg_ratio=3` | 0.3265 / 0.3265 | 0.4499 | 0.3319 | 0.9373 | 14.35s |
| `ensemble_hashing` | `max_neg_ratio=3` | 0.1930 / 0.1930 | 0.2862 | 0.2978 | 0.9664 | 19.99s |
| `ensemble_bow` | `max_neg_ratio=3` | 0.1680 / 0.1680 | 0.2737 | 0.3044 | 0.9672 | 110.39s |
| `ensemble_tfidf` | `max_neg_ratio=3` | 0.0897 / 0.0897 | 0.1482 | 0.2229 | 0.9637 | 30.61s |

*(Note: `Micro-Label Acc` (~96.4–96.9%) is misleading for imbalanced multi-label classification because ~90%+ of label cells are negative `0`, so a trivial all-zero predictor scores ~96.3%. Also, because the test set was used for comparative model selection across the baseline and ensemble variants, it should not be treated as a completely untouched final benchmark.)*

#### Base-Learner Diagnosis & Threshold Tuning
- **Why the current ensemble underperforms:** On `ensemble_hashing` (`test` n=23,935, `th=0.5`), `lr` alone achieves `Macro-F1 = 0.3267` (`Micro-F1 = 0.4502`, `toxic` recall `0.7071`), whereas `hat` predicts `0` on every sample (`Macro-F1 = 0.0000`) and `arf` performs poorly on sparse hashed text (`Macro-F1 = 0.0573`, `Macro AP = 0.0558`). Unweighted probability averaging suppresses `LogisticRegression` predictions, dropping `ensemble` `Macro-F1` to `0.1930` (`toxic` recall `0.2175`).
- **Threshold & sampling tuning (validation-only):** Tuning `threshold` on `val` selects `0.4` for `ensemble_hashing` (`val` Macro-F1 `0.3077`), raising `test` `Macro-F1` to `0.2991` (`Micro-F1 = 0.4327`) — still below `baseline_hashing_lr_full`.
- **Runtime & limitations:** Full evaluation script runtime was **23m 12s** on CPU (Intel Core Ultra 5, 16 GB RAM, no GPU). Training was capped at `6,000` rows for CPU feasibility, and rare labels (`threat`, `identity_hate`) remain difficult under sparse online models. Detailed JSON, Markdown, and plots are saved locally under `outputs/`.

---

## Running

All commands below can be run directly from the repository root (`Vigilant/`).

### Produce data to Kafka

Stream the training CSV to the `hate_detection_train` topic:

```bash
python vigilant/producer.py
```

### Train the ensemble (consumer)

Consume the stream and train the model prequentially:

```bash
# Train using Bag-of-Words (default)
python vigilant/consumer.py

# Train using a specific embedding
python vigilant/consumer.py --embedding tfidf --offset-reset earliest
python vigilant/consumer.py --embedding hashing
python vigilant/consumer.py --embedding distilbert
python vigilant/consumer.py --embedding e5

# Train all embeddings simultaneously (single pass over stream)
python vigilant/consumer.py --embedding all

# Train all, skipping heavy NLP embedders
python vigilant/consumer.py --embedding all --skip distilbert e5

# Adjust the positive-class probability threshold (default: 0.5)
python vigilant/consumer.py --embedding bow --threshold 0.4
```

Saved models are written to `saved_models/ensemble_<embedding>.pkl` (and `saved_models/embedder_tfidf.json` for TF-IDF). Plots and metrics JSON are written to `outputs/`.

### Run inference (CLI)

After training, classify text interactively or in single-shot mode:

```bash
# Interactive mode (default: bow)
python vigilant/cli.py

# Interactive mode with TF-IDF
python vigilant/cli.py --embedding tfidf

# Single prediction with optional threshold override
python vigilant/cli.py --text "you are an idiot"
python vigilant/cli.py --embedding tfidf --threshold 0.4 --text "some input text"
```

Available embedding choices: `bow`, `tfidf`, `hashing`, `distilbert`, `e5`.

---

## Available Embedders

| Key          | Description                                          | Dependencies |
|--------------|------------------------------------------------------|--------------|
| `bow`        | Bag-of-Words (sparse token counts)                   | Core |
| `tfidf`      | Streaming TF-IDF (persisted & frozen for inference)  | Core |
| `hashing`    | Feature hashing (16,384 fixed-width sparse buckets)  | Core |
| `distilbert` | DistilBERT mean-pooled (768-dim dense)               | Optional NLP |
| `e5`         | E5-base-v2 via sentence-transformers (768-dim dense) | Optional NLP |

## Ensemble Architecture

Each of the 6 toxicity labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) is backed by an independent voting ensemble of three online learners:

- **ARF** — Adaptive Random Forest (`ARFClassifier`)
- **HAT** — Hoeffding Adaptive Tree (`HoeffdingAdaptiveTreeClassifier`)
- **LR** — Logistic Regression (`LogisticRegression` with Adam optimizer)

Predictions are made by averaging predicted probabilities across the three models per label and applying the configured threshold.
