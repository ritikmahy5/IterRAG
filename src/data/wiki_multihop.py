from typing import Any, Dict, List, Tuple

from src.data.dataset import RagDataset


class WikiMultihopDataset(RagDataset):
    def _load_examples(self) -> List[Dict[str, Any]]:
        data = self._load_json(self.data_path)
        examples = []
        for item in data:
            if not item.get("question") or not item.get("answer"):
                continue
            examples.append(item)
        return examples

    def _build_corpus(self) -> Dict[str, List[str]]:
        corpus: Dict[str, List[str]] = {}
        for example in self.examples:
            for title, sentences in example.get("context", []):
                if title not in corpus:
                    corpus[title] = sentences
                elif sentences != corpus[title]:
                    corpus[title].extend(
                        s for s in sentences if s not in corpus[title]
                    )
        return corpus

    def _gold_titles(self, example: Dict) -> set:
        supporting_facts = example.get("supporting_facts", [])
        return {title for title, _ in supporting_facts}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        return {
            "id": example.get("_id", example.get("id", "")),
            "question": example["question"],
            "answer": example["answer"],
            "type": example.get("type", ""),
            "supporting_facts": example.get("supporting_facts", []),
        }

    def get_context(self, idx: int) -> List[Dict[str, Any]]:
        example = self.examples[idx]
        gold_titles = self._gold_titles(example)
        paragraphs = []
        for title, sentences in example.get("context", []):
            paragraphs.append({
                "title": title,
                "text": " ".join(sentences) if isinstance(sentences, list)
                else str(sentences),
                "is_gold": title in gold_titles,
            })
        return paragraphs
