import torch


def collate_fn(dataset_items: list[dict]):
    """Stack fixed-length audio segments and mel spectrograms."""
    return {
        "audio": torch.stack([item["audio"] for item in dataset_items]),
        "mel": torch.stack([item["mel"] for item in dataset_items]),
        "audio_path": [item["audio_path"] for item in dataset_items],
    }
