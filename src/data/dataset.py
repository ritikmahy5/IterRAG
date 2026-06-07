import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from torch.utils.data import Dataset


class RagDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        corpus_path: Optional[str] = None,
        setting: str = "distractor",
        max_queries: Optional[int] = None,
    ):
        self.data_path = Path(data_path)
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.setting = setting
        self.examples = self._load_examples()
        if max_queries is not None:
            self.examples = self.examples[:max_queries]

    def _load_examples(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def _load_json(path: Path) -> Any:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
