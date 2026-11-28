"""Run the 3-learning-rate x 5-seed sweep with the deeper CNN.
"""

import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_from_disk

from pytorch_baseline import CCMusicDataset
from pytorch_cnn_deeper import MelCNN2L
    
def main():
    project_root = Path(__file__).resolve().parent.parent
    splits = load_from_disk(str(project_root / "data/processed/ccmusic"))
    train_dataset = CCMusicDataset(splits["train"])
    validation_dataset = CCMusicDataset(splits["validation"])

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

    learning_rates = [0.01]
    seeds = [4]
    loss_fn = nn.CrossEntropyLoss()

    log_path = project_root / "final_2L_training_log.txt"
    summary_path = project_root / "final_2L_train_summary.csv"
    checkpoint_path = project_root / "deeper_cnn_best.pt"

    with log_path.open("w") as log_file, summary_path.open(
        "w", newline=""
    ) as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=[
                "learning_rate",
                "seed",
                "best_validation_loss",
                "best_epoch",
            ],
        )
        writer.writeheader()

        for learning_rate in learning_rates:
            for seed in seeds:
                torch.manual_seed(seed)
                model = MelCNN2L()
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=learning_rate,
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=5,
                )

                best_validation_loss = float("inf")
                best_epoch = 0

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
                    average_validation_loss = (
                        total_validation_loss / len(validation_loader)
                    )
                    validation_accuracy = correct / total

                    if average_validation_loss < best_validation_loss:
                        best_validation_loss = average_validation_loss
                        best_epoch = epoch + 1
                        torch.save(model.state_dict(), checkpoint_path)

                    scheduler.step(average_validation_loss)
                    current_lr = optimizer.param_groups[0]["lr"]

                    print(
                        f"lr={learning_rate} seed={seed} epoch={epoch + 1}: "
                        f"train loss={average_train_loss:.4f} "
                        f"validation loss={average_validation_loss:.4f} "
                        f"validation accuracy={validation_accuracy:.3f} "
                        f"current lr={current_lr:.7f}",
                        file=log_file,
                        flush=True,
                    )

                writer.writerow(
                    {
                        "learning_rate": learning_rate,
                        "seed": seed,
                        "best_validation_loss": best_validation_loss,
                        "best_epoch": best_epoch,
                    }
                )
                summary_file.flush()
                print(
                    f"lr={learning_rate} seed={seed}: "
                    f"best validation loss={best_validation_loss:.4f} "
                    f"at epoch {best_epoch}",
                    file=log_file,
                    flush=True,
                )

    print(f"Training log saved to {log_path}")
    print(f"Sweep summary saved to {summary_path}")


if __name__ == "__main__":
    main()
