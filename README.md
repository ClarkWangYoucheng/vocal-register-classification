# CCMUSIC Voice Classifier

A starter project for classifying chest voice and falsetto using the CCMUSIC Chest Voice and Falsetto Dataset.

## Project layout

- `data/raw/ccmusic/` — downloaded CCMUSIC `.wav` files, kept out of version control
- `data/processed/` — normalized audio and derived features
- `data/labels/` — CCMUSIC metadata and any additional annotations
- `notebooks/` — exploratory analysis and experiments
- `src/` — reusable feature extraction, training, and evaluation code
- `models/` — saved model checkpoints
- `results/` — metrics, plots, and exported predictions

## Dataset

CCMUSIC contains 1,280 monophonic singing recordings labeled `chest` or `falsetto`.

Place the downloaded audio under `data/raw/ccmusic/`. Keep the original files unchanged.

The first model should classify `chest` versus `falsetto`. Split the data by singer when singer metadata is available; otherwise document the split strategy clearly.

