from types import SimpleNamespace

import torch

from src.models.siglip import SigLIP2Encoder


def test_text_uses_models_limit_even_if_tokenizer_has_no_limit():
    calls = []

    def process(**kwargs):
        calls.append(kwargs)
        return {"input_ids": torch.zeros((1, kwargs["max_length"]))}

    encoder = object.__new__(SigLIP2Encoder)
    encoder.device = "cpu"
    encoder.processor = process
    encoder.model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=64)),
        get_text_features=lambda input_ids: torch.tensor([[3.0, 4.0]]),
    )
    vector = encoder.encode_text("지갑 외형 설명 " * 100)
    assert calls[0]["max_length"] == 64
    assert calls[0]["truncation"] and calls[0]["padding"] == "max_length"
    assert torch.allclose(vector, torch.tensor([0.6, 0.8]))
