import random
from pathlib import Path

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LJSpeechDataset(BaseDataset):
    def __init__(self, part, data_dir=None, val_size=100, *args, **kwargs):
        """
        Args:
            part (str): dataset partition, train or val.
            data_dir (str | Path | None): directory with metadata.csv and wavs/.
            val_size (int): number of utterances reserved for validation.
        """
        assert part in ("train", "val")
        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "LJSpeech-1.1"
        self._data_dir = Path(data_dir)
        index = self._create_index(part, val_size)
        kwargs.setdefault("random_crop", part == "train")
        super().__init__(index, *args, **kwargs)

    def _create_index(self, part, val_size):
        """
        Args:
            part (str): dataset partition.
            val_size (int): number of validation utterances.
        Returns:
            index (list[dict]): records containing audio paths.
        """
        index = []
        with (self._data_dir / "metadata.csv").open() as f:
            for line in f:
                utterance_id = line.split("|")[0]
                audio_path = self._data_dir / "wavs" / f"{utterance_id}.wav"
                index.append({"path": str(audio_path)})
        if not 0 < val_size < len(index):
            raise ValueError("val_size must leave nonempty train and val splits")
        random.Random(42).shuffle(index)
        return index[val_size:] if part == "train" else index[:val_size]
