# CNN baseline: chest vs falsetto

## Data
- Dataset: CCMUSIC chest/falsetto on Hugging Face
- Split sizes: train 767, validation 256, test 257
- Singer overlap across splits: unknown; no singer IDs in the dataset fields

## Method
- Input: 22050 Hz audio converted to 128-band log-mel spectrograms
- Model: one convolution layer, ReLU, global average pooling, 2-class output
- Optimizer: Adam
- Learning rate: 0.01
- Scheduler: ReduceLROnPlateau (factor 0.5, patience 5)
- Seed: 4
- Checkpoint selection: lowest validation loss

## Results
- Best validation loss / epoch: [copy from final_training_summary.csv]
- Test accuracy: 0.844
- Test confusion matrix (rows = actual; columns = predicted):
  [[115, 13],
   [27, 102]]

## Artifacts
- Training code: src/pytorch_baseline.py
- Checkpoint: final_model.pt
- Epoch log: final_training_log.txt
- Run summary: final_training_summary.csv