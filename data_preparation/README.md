# Egyptian Dialect to Structured Data

**Phase 1 · Data Engineering and Annotation**

*Prepared by Mina*

This project prepares 27,000 synthetic Egyptian Arabic messages for intent classification, named entity recognition (NER) and slot filling. The annotated CSV files are ready to use in `output/clean_data`.

## Quick start

Open the extracted `data_preparation` folder in VS Code. The preparation script and tests run offline with Python 3.10 or later and the Python standard library.

To rebuild the dataset and run all eight tests, run these commands from the project folder.

```bash
python prepare_dataset.py
python -m unittest -v
```

For a guided walkthrough, open `01_data_preparation.ipynb` in Jupyter or VS Code and select **Run All**. The first code cell rebuilds the CSV files with a fixed random seed of 42.

## Dataset

Each row in `data/templates.csv` assigns one sentence pattern to a domain, intent and split. The file `data/values.json` supplies the allowed values for each field. The vocabulary combines selected terms from earlier project files with additional Egyptian expressions, sample names and numbers.

| Split | Base patterns | Messages | Share |
| --- | ---: | ---: | ---: |
| Training | 360 | 18,900 | 70% |
| Validation | 90 | 4,050 | 15% |
| Test | 90 | 4,050 | 15% |
| **Total** | **540** | **27,000** | **100%** |

The six domains are transportation, food, shopping, accommodation, healthcare and administrative appointments. Each domain contains 900 messages for each of the five intents.

| Intent | Example request in English |
| --- | --- |
| `Booking` | Reserve a train ticket for tomorrow. |
| `Order` | Send a taxi to my address. |
| `Inquiry` | How much does cancellation cost? |
| `Cancellation` | Cancel my reservation. |
| `Modification` | Move my appointment from 5 PM to 7 PM. |

Each base pattern belongs to a single split. Training includes 2,700 spelling and wording variants. Each variant links to its original message through `Parent_ID` and retains the original intent, domain and slot values.

## Read a training example

```python
from prepare_dataset import OUTPUT, read_csv, tokenize

row = next(read_csv(OUTPUT / "train_dataset.csv"))
print(row["Sentence"], row["Intent"])
print(list(zip(row["Tokens"], row["BIO_Tags"])))
print(row["Slots"])
assert tokenize(row["Sentence"]) == row["Tokens"]
```

Use `train_dataset.csv` for training, `validation_dataset.csv` for model selection and `test_dataset.csv` for final evaluation. The combined file `dataset.csv` preserves these assignments in the `Split` column. Use only `Sentence` as input to the intent classifier to prevent label leakage.

## Annotation guide

- **BIO tags.** `B-` marks the first token of an entity, `I-` marks each following token in that entity and `O` marks a token outside any entity.
- **Positions.** The `start` and `end` fields in `Entities` refer to token indices. Each pair in `Offsets` refers to character positions in the original sentence. Both use zero-based indices and exclude the end position.
- **Slot values.** `Slots` preserves the original wording. When a customer moves an appointment from 5 PM to 7 PM, `old_time` holds the previous time and `time` holds the requested time. Unspecified fields stay absent.
- **Token alignment.** If preprocessing changes token boundaries, realign the BIO tags before training the NER model.

The file `quality_report.json` summarizes the generated dataset. To measure performance on real requests, evaluate the model separately on anonymized messages from real users.
