"""Train a small classifier on frozen HuBERT audio representations."""

import csv
import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoFeatureExtractor, HubertModel


MODEL_ID = "facebook/hubert-base-ls960"
SAMPLE_RATE = 16_000
CLIP_SECONDS = 0.5
NUM_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
SEED = 4
CLASSIFIER_LEARNING_RATE = 0.001
EPOCHS = 100


class CCMusicWaveformDataset(Dataset):
    """Load CCMUSIC audio as fixed-length mono waveforms for HuBERT."""

    def __init__(self, split):
        self.split = split.cast_column("audio", Audio(decode=False))

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        row = self.split[index]
        audio = row["audio"]
        source = (
            io.BytesIO(audio["bytes"])
            if audio["bytes"] is not None
            else audio["path"]
        )
        waveform, sample_rate = sf.read(
            source,
            dtype="float32",
            always_2d=True,
        )
        waveform = waveform.mean(axis=1)

        if sample_rate != SAMPLE_RATE:
            waveform = librosa.resample(
                waveform,
                orig_sr=sample_rate,
                target_sr=SAMPLE_RATE,
            )

        # CCMUSIC clips are about 0.5 seconds; make batch lengths consistent.
        if len(waveform) > NUM_SAMPLES:
            waveform = waveform[:NUM_SAMPLES]
        elif len(waveform) < NUM_SAMPLES:
            waveform = np.pad(waveform, (0, NUM_SAMPLES - len(waveform)))

        x = torch.from_numpy(np.asarray(waveform, dtype=np.float32).copy())
        y = torch.tensor(row["singing_method"], dtype=torch.long)
        return x, y


class LinearVoiceClassifier(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.classifier = nn.Linear(embedding_size, 2)

    def forward(self, embeddings):
        return self.classifier(embeddings)


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_embeddings(dataset, encoder, feature_extractor, device, layer):
    """Run frozen HuBERT once and mean-pool its time-frame representations."""
    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    all_embeddings = []
    all_labels = []

    for waveforms, labels in loader:
        inputs = feature_extractor(
            [waveform.numpy() for waveform in waveforms],
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(device)

        with torch.inference_mode():
            outputs = encoder(input_values, output_hidden_states=True)
            frame_embeddings = outputs.hidden_states[layer]
            clip_embeddings = frame_embeddings.mean(dim=1)

        all_embeddings.append(clip_embeddings.cpu())
        all_labels.append(labels)

    return torch.cat(all_embeddings), torch.cat(all_labels)


def main():
    project_root = Path(__file__).resolve().parent.parent
    splits = load_from_disk(str(project_root / "data/processed/ccmusic"))
    train_dataset = CCMusicWaveformDataset(splits["train"])
    validation_dataset = CCMusicWaveformDataset(splits["validation"])

    device = choose_device()
    print(f"Using device: {device}")
    print(f"Loading frozen encoder: {MODEL_ID}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    encoder = HubertModel.from_pretrained(MODEL_ID).to(device)
    encoder.requires_grad_(False)
    encoder.eval()

    # Hidden-state indices 3, 6, 9, and 12 sample early, middle, and final layers.
    layer_indices = np.arange(1, 13)
    log_path = project_root / "hubert_layer_sweep_log.txt"
    checkpoint_path = project_root / "hubert_best_layer_head.pt"
    summary_path = project_root / "hubert_layer_sweep_summary.csv"
    loss_fn = nn.CrossEntropyLoss()

    results = []
    best_overall_validation_loss = float("inf")
    best_overall_accuracy = 0.0
    best_layer = None
    best_epoch = 0

    with log_path.open("w") as log_file:
        for layer_index in layer_indices:
            print(f"Extracting embeddings for layer {layer_index}...")
            train_embeddings, train_labels = extract_embeddings(
                train_dataset,
                encoder,
                feature_extractor,
                device,
                layer_index,
            )
            validation_embeddings, validation_labels = extract_embeddings(
                validation_dataset,
                encoder,
                feature_extractor,
                device,
                layer_index,
            )

            # Each layer gets a fresh classifier, optimizer, and scheduler.
            torch.manual_seed(SEED)
            classifier = LinearVoiceClassifier(train_embeddings.shape[1])
            optimizer = torch.optim.Adam(
                classifier.parameters(),
                lr=CLASSIFIER_LEARNING_RATE,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=5,
            )
            train_feature_loader = DataLoader(
                TensorDataset(train_embeddings, train_labels),
                batch_size=32,
                shuffle=True,
            )

            layer_best_validation_loss = float("inf")
            layer_best_accuracy = 0.0
            layer_best_epoch = 0

            for epoch in range(EPOCHS):
                classifier.train()
                total_train_loss = 0.0

                for embeddings, labels in train_feature_loader:
                    optimizer.zero_grad()
                    scores = classifier(embeddings)
                    loss = loss_fn(scores, labels)
                    loss.backward()
                    optimizer.step()
                    total_train_loss += loss.item()

                classifier.eval()
                with torch.no_grad():
                    scores = classifier(validation_embeddings)
                    validation_loss = loss_fn(scores, validation_labels)
                    current_validation_loss = validation_loss.item()
                    predictions = scores.argmax(dim=1)
                    correct = (predictions == validation_labels).sum().item()

                average_train_loss = total_train_loss / len(train_feature_loader)
                validation_accuracy = correct / len(validation_labels)

                if current_validation_loss < layer_best_validation_loss:
                    layer_best_validation_loss = current_validation_loss
                    layer_best_accuracy = validation_accuracy
                    layer_best_epoch = epoch + 1

                if current_validation_loss < best_overall_validation_loss:
                    best_overall_validation_loss = current_validation_loss
                    best_overall_accuracy = validation_accuracy
                    best_layer = layer_index
                    best_epoch = epoch + 1
                    torch.save(
                        {
                            "encoder": MODEL_ID,
                            "layer_index": layer_index,
                            "classifier_state_dict": classifier.state_dict(),
                            "validation_loss": current_validation_loss,
                            "validation_accuracy": validation_accuracy,
                            "epoch": epoch + 1,
                        },
                        checkpoint_path,
                    )

                scheduler.step(current_validation_loss)
                current_lr = optimizer.param_groups[0]["lr"]

                print(
                    f"layer={layer_index} epoch={epoch + 1}: "
                    f"train loss={average_train_loss:.4f} "
                    f"validation loss={current_validation_loss:.4f} "
                    f"validation accuracy={validation_accuracy:.3f} "
                    f"lr={current_lr:.7f}",
                    file=log_file,
                    flush=True,
                )

            results.append(
                {
                    "layer_index": layer_index,
                    "classifier_learning_rate": CLASSIFIER_LEARNING_RATE,
                    "seed": SEED,
                    "best_validation_loss": layer_best_validation_loss,
                    "best_validation_accuracy": layer_best_accuracy,
                    "best_epoch": layer_best_epoch,
                    "selected": layer_index == best_layer,
                }
            )
            print(
                f"Layer {layer_index}: best validation loss "
                f"{layer_best_validation_loss:.4f} at epoch {layer_best_epoch}"
            )

    # A later layer may beat an earlier one, so mark the winner after all layers run.
    for result in results:
        result["selected"] = result["layer_index"] == best_layer

    del encoder

    with summary_path.open("w", newline="") as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=[
                "layer_index",
                "classifier_learning_rate",
                "seed",
                "best_validation_loss",
                "best_validation_accuracy",
                "best_epoch",
                "selected",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Training log saved to {log_path}")
    print(f"Best classifier checkpoint saved to {checkpoint_path}")
    print(f"Layer comparison saved to {summary_path}")
    print(f"Selected HuBERT layer: {best_layer}")
    print(
        f"Best validation loss: {best_overall_validation_loss:.4f} "
        f"at epoch {best_epoch}"
    )
    print(f"Accuracy at that epoch: {best_overall_accuracy:.3f}")
    print("The test split was not used.")


if __name__ == "__main__":
    main()
