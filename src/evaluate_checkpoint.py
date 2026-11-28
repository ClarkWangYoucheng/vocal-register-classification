from pathlib import Path

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from pytorch_baseline import CCMusicDataset, MelCNN

def main():
    project_root = Path(__file__).resolve().parent.parent
    splits = load_from_disk(str(project_root / "data/processed/ccmusic"))

    test_dataset = CCMusicDataset(splits["test"])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = MelCNN()
    checkpoint_path = project_root / "final_model.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            scores = model(images)
            predictions = scores.argmax(dim=1)
            all_predictions.append(predictions)
            all_labels.append(labels)

    actual = torch.cat(all_labels)
    predicted = torch.cat(all_predictions)

    matrix = torch.bincount(
        actual * 2 + predicted,
        minlength=4,
    ).reshape(2, 2)

    print("Rows: actual; columns: predicted")
    print("Class order: falsetto, chest")
    print(matrix)
    print(f"Test accuracy: {matrix.diag().sum().item() / matrix.sum().item():.3f}")


if __name__ == "__main__":
    main()