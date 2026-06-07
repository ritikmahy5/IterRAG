from typing import Dict, List, Optional

from transformers import AutoTokenizer


class TextChunker:
    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 64,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def chunk_corpus(
        self, corpus: Dict[str, List[str]]
    ) -> List[Dict[str, str]]:
        chunks = []
        for title, sentences in corpus.items():
            text = " ".join(sentences)
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) <= self.chunk_size:
                chunks.append({
                    "title": title,
                    "text": text,
                    "chunk_id": f"{title}__0",
                })
                continue

            stride = self.chunk_size - self.chunk_overlap
            for i in range(0, len(tokens), stride):
                chunk_tokens = tokens[i : i + self.chunk_size]
                if len(chunk_tokens) < self.chunk_size // 4:
                    continue
                chunk_text = self.tokenizer.decode(
                    chunk_tokens, skip_special_tokens=True
                )
                chunks.append({
                    "title": title,
                    "text": chunk_text,
                    "chunk_id": f"{title}__{i // stride}",
                })
        return chunks

    def chunk_text(self, text: str, title: str = "") -> List[Dict[str, str]]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= self.chunk_size:
            return [{"title": title, "text": text, "chunk_id": f"{title}__0"}]

        chunks = []
        stride = self.chunk_size - self.chunk_overlap
        for i in range(0, len(tokens), stride):
            chunk_tokens = tokens[i : i + self.chunk_size]
            if len(chunk_tokens) < self.chunk_size // 4:
                continue
            chunk_text = self.tokenizer.decode(
                chunk_tokens, skip_special_tokens=True
            )
            chunks.append({
                "title": title,
                "text": chunk_text,
                "chunk_id": f"{title}__{i // stride}",
            })
        return chunks
