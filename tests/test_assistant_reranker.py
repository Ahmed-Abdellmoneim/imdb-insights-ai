"""The real cross-encoder, when its model files are present (they are downloaded on first use)."""

import pytest

from imdb_insights.assistant import reranker
from imdb_insights.config import get_settings

MODEL_DIR = reranker.default_model_dir(get_settings().data_dir)


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="reranker not downloaded")
def test_relevant_passage_scores_higher():
    model = reranker.Reranker(MODEL_DIR)
    ids = ["off", "on"]
    texts = [
        "The costumes are colourful and the cast seems to enjoy themselves.",
        "Hans Zimmer's organ-heavy score is loud, and it often drowns out the dialogue.",
    ]
    assert model.rerank("Is the music too loud?", ids, texts) == ["on", "off"]
    assert model.score("anything", []).shape == (0,)
