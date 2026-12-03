"""Cross-encoder reranking of search candidates (ms-marco-MiniLM-L6-v2, ONNX Runtime on CPU).

The bi-encoder (``embedder``) and BM25 score a query and a passage separately; a
cross-encoder reads them together, so it judges whether the passage actually answers the
question. It is too slow to score every passage, so it reorders only the hybrid search's
top ``RERANK_CANDIDATES``. On the retrieval benchmark (``reports/retrieval_eval.md``) this
raised recall@6 within a movie from 82% to 92%. The model is pinned by revision and
SHA-256, like the embedder, and downloaded once.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np

REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"  # Apache-2.0
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}
MODEL_SHA256 = "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
MAX_TOKENS = 512
RERANK_CANDIDATES = 20  # 30 scored the same on the benchmark, at 1.5x the time


def ensure_model(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    for local_name, repo_path in FILES.items():
        if not (model_dir / local_name).exists():
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(REPO, repo_path, revision=REVISION)
            shutil.copyfile(downloaded, model_dir / local_name)
    digest = hashlib.sha256((model_dir / "model.onnx").read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"{model_dir / 'model.onnx'} has unexpected SHA-256 {digest}")
    return model_dir


class Reranker:
    def __init__(self, model_dir: Path, *, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ensure_model(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance logits, one per passage (higher is more relevant)."""
        if not passages:
            return np.empty(0, dtype=np.float32)
        batch = self.tokenizer.encode_batch([(query, p) for p in passages])
        feed = {
            "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in batch], dtype=np.int64),
        }
        return self.session.run(None, feed)[0][:, 0]

    def rerank(self, query: str, ids: list[str], texts: list[str]) -> list[str]:
        """``ids`` reordered by relevance; ties keep their original order."""
        scores = self.score(query, texts)
        return [ids[i] for i in np.argsort(-scores, kind="stable")]


def default_model_dir(data_dir: Path) -> Path:
    return data_dir / "models" / "ms-marco-MiniLM-L6-v2"
