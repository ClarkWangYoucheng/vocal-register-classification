from collections import Counter

from datasets import Audio, load_from_disk

splits = load_from_disk("data/processed/ccmusic")
train = splits["train"].cast_column("audio", Audio(decode=False))

print(splits)
print("Train features:", train.features)

row = train[0]
label_names = train.features["label"].names
gender_names = train.features["gender"].names
method_names = train.features["singing_method"].names

print("Columns:", train.column_names)
print("First audio keys:", row["audio"].keys())
print("First audio path:", row["audio"].get("path"))
print("First audio bytes:", len(row["audio"].get("bytes") or b""))
print("First label:", label_names[row["label"]])
print("First gender:", gender_names[row["gender"]])
print("First singing method:", method_names[row["singing_method"]])

for split_name, split in splits.items():
    print(split_name, Counter(split["singing_method"]))
