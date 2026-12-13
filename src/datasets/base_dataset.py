import soundfile as sf
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """Base class for the datasets."""

    def __init__(
        self,
        index,
        limit=None,
        instance_transforms=None,
        segment_size=8192,
        random_crop=True,
    ):
        self._index = index[:limit]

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
        """Load an audio segment and its mel spectrogram."""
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

        return instance_data

    def __len__(self):
        """Get length of the dataset (length of the index)."""
        return len(self._index)

    def load_audio(self, path):
        """Load mono audio from disk."""
        audio, sr = sf.read(path, dtype="float32")
        if sr != self.target_sr or audio.ndim != 1:
            raise ValueError(f"Expected mono audio at {self.target_sr} Hz: {path}")
        return torch.from_numpy(audio).unsqueeze(0)

    def get_spectrogram(self, audio):
        return self.instance_transforms["get_spectrogram"](audio)
