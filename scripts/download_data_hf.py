import json
import logging
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_hotpotqa():
    logger.info("Loading HotpotQA from HuggingFace...")
    train = load_dataset("hotpot_qa", "distractor", split="train")
    dev = load_dataset("hotpot_qa", "distractor", split="validation")

    out_dir = DATA_DIR / "hotpotqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_out = out_dir / "hotpot_train_v1.1.json"
    dev_out = out_dir / "hotpot_dev_distractor_v1.json"

    _save_to_json(train, train_out, "question", "answer", "supporting_facts", "context")
    _save_to_json(dev, dev_out, "question", "answer", "supporting_facts", "context")

    logger.info("HotpotQA saved: train=%s, dev=%s", len(train), len(dev))


def download_wiki_multihop():
    logger.info("Loading 2WikiMultihopQA from HuggingFace...")
    data = load_dataset("wiki_multihop_qa", split="train")
    split_idx = int(len(data) * 0.9)
    train = data.select(range(split_idx))
    dev = data.select(range(split_idx, len(data)))

    out_dir = DATA_DIR / "2wikimultihop"
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_to_json(train, out_dir / "train.json", "question", "answer", "supporting_facts", "context")
    _save_to_json(dev, out_dir / "dev.json", "question", "answer", "supporting_facts", "context")

    logger.info("2WikiMultihopQA saved: train=%s, dev=%s", len(train), len(dev))


def _save_to_json(dataset, path, *fields):
    examples = []
    for item in dataset:
        example = {}
        for f in fields:
            if f == "supporting_facts":
                facts = item.get("supporting_facts", {})
                if isinstance(facts, dict):
                    example["supporting_facts"] = [
                        [title, sent_id]
                        for title, sent_ids in facts.items()
                        for sent_id in ([sent_ids] if isinstance(sent_ids, int) else sent_ids)
                    ]
            elif f == "context":
                ctx = item.get("context", {})
                if isinstance(ctx, dict):
                    example["context"] = [
                        [title, sentences if isinstance(sentences, list) else [sentences]]
                        for title, sentences in ctx.items()
                    ]
            else:
                example[f] = item.get(f, "")
        example["_id"] = item.get("id", str(hash(example.get("question", ""))))
        examples.append(example)

    with open(path, "w") as f:
        json.dump(examples, f)
    logger.info("  Saved %d examples to %s", len(examples), path)


if __name__ == "__main__":
    download_hotpotqa()
    download_wiki_multihop()
    logger.info("All data downloaded to %s/", DATA_DIR)
