import io
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from torch.utils.data import Dataset, DataLoader
from torch import nn


class CCMusicDataset(Dataset):
    def __init__(self, split, sample_rate=22050):
        self.split = split.cast_column("audio", Audio(decode=False))
        self.sample_rate = sample_rate
    
    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        row = self.split[index]
        audio = row["audio"]
        source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
        waveform, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1)
        if sample_rate != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=self.sample_rate)

        mel_power = librosa.feature.melspectrogram(
            y=waveform, sr=self.sample_rate, n_fft=2048, hop_length=512, n_mels=128
        )
        log_mel = librosa.power_to_db(mel_power, ref=np.max)
        x = torch.from_numpy(log_mel).unsqueeze(0)
        y = torch.tensor(row["singing_method"], dtype=torch.long)
        return x, y

class MelCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
        
def main():
    project_root = Path(__file__).resolve().parent.parent
    splits = load_from_disk(str(project_root / "data/processed/ccmusic"))
    train_dataset = CCMusicDataset(splits["train"])
    validation_dataset = CCMusicDataset(splits["validation"])
    test_dataset = CCMusicDataset(splits["test"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=32,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
    )

    # Final run settings chosen from the learning-rate comparison.
    learning_rate = 0.01
    seed = 4
    torch.manual_seed(seed)

    model = MelCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    log_path = project_root / "final_training_log.txt"
    checkpoint_path = project_root / "final_model.pt"
    summary_path = project_root / "final_training_summary.csv"

    best_validation_loss = float("inf")
    best_epoch = 0

    with log_path.open("w") as log_file:
        for epoch in range(100):
            model.train()
            total_train_loss = 0.0

            for images, labels in train_loader:
                optimizer.zero_grad()
                scores = model(images)
                loss = loss_fn(scores, labels)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

            model.eval()
            correct = 0
            total = 0
            total_validation_loss = 0.0

            with torch.no_grad():
                for images, labels in validation_loader:
                    scores = model(images)
                    predictions = scores.argmax(dim=1)
                    correct += (predictions == labels).sum().item()
                    total += labels.size(0)
                    loss = loss_fn(scores, labels)
                    total_validation_loss += loss.item()

            average_train_loss = total_train_loss / len(train_loader)
            average_validation_loss = total_validation_loss / len(validation_loader)
            validation_accuracy = correct / total

            if average_validation_loss < best_validation_loss:
                best_validation_loss = average_validation_loss
                best_epoch = epoch + 1
                torch.save(model.state_dict(), checkpoint_path)

            scheduler.step(average_validation_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"epoch {epoch + 1}: "
                f"train loss={average_train_loss:.4f} "
                f"validation loss={average_validation_loss:.4f} "
                f"validation accuracy={validation_accuracy:.3f} "
                f"lr={current_lr:.7f}",
                file=log_file,
                flush=True,
            )

    # Load the best validation checkpoint, then evaluate on the test split once.
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    correct = 0
    total = 0
    total_test_loss = 0.0

    test_predictions = []
    test_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            scores = model(images)
            predictions = scores.argmax(dim=1)

            test_predictions.append(predictions)
            test_labels.append(labels)
            
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            loss = loss_fn(scores, labels)
            total_test_loss += loss.item()
    
    actual = torch.cat(test_labels)
    predicted = torch.cat(test_predictions)

    matrix = torch.bincount(
        actual * 2 + predicted,
        minlength=4,
    ).reshape(2, 2)

    print("Rows: actual; columns: predicted")
    print("Class order: falsetto, chest")
    print(matrix)

    average_test_loss = total_test_loss / len(test_loader)
    test_accuracy = correct / total

    with summary_path.open("w", newline="") as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=[
                "learning_rate",
                "seed",
                "best_validation_loss",
                "best_epoch",
                "test_loss",
                "test_accuracy",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "learning_rate": learning_rate,
                "seed": seed,
                "best_validation_loss": best_validation_loss,
                "best_epoch": best_epoch,
                "test_loss": average_test_loss,
                "test_accuracy": test_accuracy,
            }
        )

    print(f"Training log saved to {log_path}")
    print(f"Best checkpoint saved to {checkpoint_path}")
    print(f"Summary saved to {summary_path}")
    print(f"Best validation loss: {best_validation_loss:.4f} at epoch {best_epoch}")
    print(f"Test loss: {average_test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.3f}")

if __name__ == "__main__":
    main()


