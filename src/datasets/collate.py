import torch


def collate_fn(dataset_items: list[dict]):
    """
    Stack fixed-length audio segments and mel spectrograms.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    return {
        "audio": torch.stack([item["audio"] for item in dataset_items]),
        "mel": torch.stack([item["mel"] for item in dataset_items]),
        "audio_path": [item["audio_path"] for item in dataset_items],
    }
