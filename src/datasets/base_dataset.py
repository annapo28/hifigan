import logging
import random
from typing import List

import soundfile as sf
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class BaseDataset(Dataset):
    """
    Base class for the datasets.

    Given a proper index (list[dict]), allows to process different datasets
    for the same task in the identical manner. Therefore, to work with
    several datasets, the user only have to define index in a nested class.
    """

    def __init__(
        self,
        index,
        limit=None,
        shuffle_index=False,
        instance_transforms=None,
        segment_size=8192,
        random_crop=True,
    ):
        """
        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as the audio path.
            limit (int | None): if not None, limit the total number of elements
                in the dataset to 'limit' elements.
            shuffle_index (bool): if True, shuffle the index. Uses python
                random package with seed 42.
            instance_transforms (dict[Callable] | None): transforms that
                should be applied on the instance. Depend on the
                tensor name.
            segment_size (int): number of audio samples in a segment.
            random_crop (bool): use a random segment instead of the beginning.
        """
        self._assert_index_is_valid(index)

        index = self._shuffle_and_limit_index(index, limit, shuffle_index)
        self._index: List[dict] = index

        self.instance_transforms = instance_transforms
        self.segment_size = segment_size
        self.random_crop = random_crop
        mel = self.instance_transforms["get_spectrogram"].mel_spectrogram
        self.hop_length = mel.hop_length
        self.target_sr = mel.sample_rate
        if segment_size <= mel.n_fft // 2 or segment_size % self.hop_length:
            raise ValueError(
                "segment_size must exceed n_fft / 2 and be divisible by hop_length"
            )

    def __getitem__(self, ind):
        """
        Get element from the index, preprocess it, and combine it
        into a dict.

        Notice that the choice of key names is defined by the template user.
        However, they should be consistent across dataset getitem, collate_fn,
        loss_function forward method, and model forward method.

        Args:
            ind (int): index in the self.index list.
        Returns:
            instance_data (dict): dict, containing instance
                (a single dataset element).
        """
        data_dict = self._index[ind]
        audio_path = data_dict["path"]
        audio = self.load_audio(audio_path)
        if audio.shape[-1] < self.segment_size:
            audio = F.pad(audio, (0, self.segment_size - audio.shape[-1]))
        max_start = (audio.shape[-1] - self.segment_size) // self.hop_length
        start = torch.randint(max_start + 1, ()).item() if self.random_crop else 0
        start *= self.hop_length
        audio = audio[:, start : start + self.segment_size]
        mel = self.get_spectrogram(audio).squeeze(0)
        mel = mel[:, : self.segment_size // self.hop_length]
        instance_data = {"audio": audio, "mel": mel, "audio_path": audio_path}
        instance_data = self.preprocess_data(instance_data)

        return instance_data

    def __len__(self):
        """
        Get length of the dataset (length of the index).
        """
        return len(self._index)

    def load_audio(self, path):
        """
        Load mono audio from disk.

        Args:
            path (str): path to the audio file.
        Returns:
            audio (Tensor): waveform with shape [1, T].
        """
        audio, sr = sf.read(path, dtype="float32")
        if sr != self.target_sr or audio.ndim != 1:
            raise ValueError(f"Expected mono audio at {self.target_sr} Hz: {path}")
        return torch.from_numpy(audio).unsqueeze(0)

    def get_spectrogram(self, audio):
        """
        Args:
            audio (Tensor): waveform with shape [1, T].
        Returns:
            spectrogram (Tensor): mel spectrogram with shape [1, n_mels, frames].
        """
        return self.instance_transforms["get_spectrogram"](audio)

    def preprocess_data(self, instance_data):
        """
        Preprocess data with instance transforms.

        Each tensor in a dict undergoes its own transform defined by the key.

        Args:
            instance_data (dict): dict, containing instance
                (a single dataset element).
        Returns:
            instance_data (dict): dict, containing instance
                (a single dataset element) (possibly transformed via
                instance transform).
        """
        if self.instance_transforms is not None:
            for transform_name in self.instance_transforms.keys():
                if transform_name == "get_spectrogram":
                    continue
                instance_data[transform_name] = self.instance_transforms[
                    transform_name
                ](instance_data[transform_name])
        return instance_data

    @staticmethod
    def _filter_records_from_dataset(
        index: list,
    ) -> list:
        """
        Filter some of the elements from the dataset depending on
        some condition.

        This is not used in the example. The method should be called in
        the __init__ before shuffling and limiting.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        Returns:
            index (list[dict]): list, containing dict for each element of
                the dataset that satisfied the condition. The dict has
                required metadata information, such as label and object path.
        """
        # Filter logic
        pass

    @staticmethod
    def _assert_index_is_valid(index):
        """
        Check the structure of the index and ensure it satisfies the desired
        conditions.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        """
        for entry in index:
            assert "path" in entry, (
                "Each dataset item should include field 'path'" " - path to audio file."
            )

    @staticmethod
    def _sort_index(index):
        """
        Sort index via some rules.

        This is not used in the example. The method should be called in
        the __init__ before shuffling and limiting and after filtering.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        Returns:
            index (list[dict]): sorted list, containing dict for each element
                of the dataset. The dict has required metadata information,
                such as label and object path.
        """
        return sorted(index, key=lambda x: x["KEY_FOR_SORTING"])

    @staticmethod
    def _shuffle_and_limit_index(index, limit, shuffle_index):
        """
        Shuffle elements in index and limit the total number of elements.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
            limit (int | None): if not None, limit the total number of elements
                in the dataset to 'limit' elements.
            shuffle_index (bool): if True, shuffle the index. Uses python
                random package with seed 42.
        """
        if shuffle_index:
            random.seed(42)
            random.shuffle(index)

        if limit is not None:
            index = index[:limit]
        return index
