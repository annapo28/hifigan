from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir):
        self.transcriptions = sorted((Path(data_dir) / "transcriptions").glob("*.txt"))

        if not self.transcriptions:
            raise FileNotFoundError(f"No transcriptions/*.txt in {data_dir}")

    def __len__(self):
        return len(self.transcriptions)

    def __getitem__(self, index):
        path = self.transcriptions[index]
        return {"id": path.stem, "text": path.read_text(encoding="utf-8").strip()}
