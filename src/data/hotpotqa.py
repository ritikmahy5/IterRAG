from typing import Any, Dict, List, Tuple

from src.data.dataset import RagDataset


class HotpotQADataset(RagDataset):
    def _load_examples(self) -> List[Dict[str, Any]]:
        data = self._load_json(self.data_path)
        examples = []
        for item in data:
            if len(item.get("supporting_facts", [])) == 0:
                continue
            examples.append(item)
        return examples

    def _build_corpus(self) -> Dict[str, List[str]]:
        if self.setting == "distractor":
            return self._build_distractor_corpus()
        return self._build_fullwiki_corpus()

    def _build_distractor_corpus(self) -> Dict[str, List[str]]:
        corpus: Dict[str, List[str]] = {}
        for example in self.examples:
            for title, sentences in example.get("context", []):
                if title not in corpus:
                    corpus[title] = sentences
                else:
                    if sentences != corpus[title]:
                        corpus[title].extend(
                            s for s in sentences if s not in corpus[title]
                        )
        return corpus

    def _build_fullwiki_corpus(self) -> Dict[str, List[str]]:
        if not self.corpus_path or not self.corpus_path.exists():
            raise FileNotFoundError(
                f"Corpus path {self.corpus_path} does not exist. "
                "For fullwiki setting, provide a valid corpus_path."
            )
        corpus: Dict[str, List[str]] = {}
        for file_path in sorted(self.corpus_path.iterdir()):
            if file_path.suffix == ".json":
                item = self._load_json(file_path)
                for title, sentences in item.get("context", []):
                    corpus[title] = sentences
        return corpus

    def _gold_titles(self, example: Dict) -> set:
        return {title for title, _ in example.get("supporting_facts", [])}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        return {
            "id": example["_id"],
            "question": example["question"],
            "answer": example["answer"],
            "type": example.get("type", ""),
            "level": example.get("level", ""),
            "supporting_facts": example["supporting_facts"],
        }

    def get_context(self, idx: int) -> List[Dict[str, Any]]:
        example = self.examples[idx]
        gold_titles = self._gold_titles(example)
        paragraphs = []
        for title, sentences in example.get("context", []):
            paragraphs.append({
                "title": title,
                "text": " ".join(sentences),
                "is_gold": title in gold_titles,
            })
        return paragraphs
