from datasets import load_dataset

dataset = load_dataset(
    "ccmusic-database/chest_falsetto",
    cache_dir="data/processed/hf_cache",
)

dataset.save_to_disk("data/processed/ccmusic")