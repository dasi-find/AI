import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import main
from src.models.bundle import ModelBundle

client = TestClient(main.app)


def photo(color="navy", fmt="JPEG", size=(160, 120), bg="white"):
    image = Image.new("RGB", size, bg)
    ImageDraw.Draw(image).ellipse((40, 35, 120, 85), color)
    data = io.BytesIO()
    image.save(data, format=fmt)
    return base64.b64encode(data.getvalue()).decode("ascii")


@pytest.fixture
def captured(monkeypatch):
    seen = []

    class Model:
        def encode_image(self, im):
            seen.append(im.copy())
            return torch.tensor([1.0, 0.0])

    bundle = ModelBundle()
    bundle._siglip = Model()
    monkeypatch.setattr(bundle, "text_embedding", lambda _: np.array([0, 1]))
    monkeypatch.setattr(bundle, "visual_text_embedding", lambda _: np.array([1, 0]))
    monkeypatch.setattr(main, "models", bundle)
    return seen


def rank(search, found):
    return client.post("/v1/rankings", json={
        "search": {"searchId": "q", "category": "지갑", **search},
        "candidates": [{"itemId": "1", "category": "지갑", **found}],
    })


@pytest.mark.parametrize(("color", "background", "fmt"), [
    ("navy", "white", "JPEG"), ("white", "black", "PNG"), ("red", "gray", "WEBP")
])
def test_foreground_and_pairs(captured, color, background, fmt):
    a = photo(color, fmt, bg=background)
    b = photo("green")
    response = rank({"imageBase64": a, "visualText": "검정"}, {"imageBase64": b, "visualText": "지갑"})
    assert response.status_code == 200
    assert a not in response.text and b not in response.text
    match = response.json()["topCandidates"][0]
    assert match["scores"]["image"] == match["scores"]["imageText"] == 1.0
    assert list(match["imageTextDetails"].values()) == [1.0, 1.0]
    assert len(captured) == 2
    image = captured[0]
    assert 80 < image.width < 160 and 50 < image.height < 120
    assert image.getpixel((0, 0)) == (127, 127, 127)
    assert image.getpixel((image.width//2, image.height//2)) != (127, 127, 127)
    assert not image.getexif()


def test_ambiguous_background_keeps_complete_image(captured):
    image = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((15, 35, 60, 85), "black")
    draw.rectangle((100, 35, 145, 85), "black")
    data = io.BytesIO()
    image.save(data, format="PNG")
    rank({"imageBase64": base64.b64encode(data.getvalue()).decode("ascii")}, {"visualText": "a"})
    assert captured[0].size == image.size


def test_fallback_and_reuse_do_not_need_path_or_url(captured):
    data = photo()
    for _ in range(2):
        response = rank({"imageBase64": "bad!"}, {"imageBase64": data})
        hit = response.json()["topCandidates"][0]
        assert hit["scores"]["image"] is None and hit["finalScore"] == 1.0
        response = rank({"imageBase64": data}, {"imageBase64": data})
        assert response.json()["topCandidates"][0]["scores"]["image"] == 1.0
    assert len(captured) == 1
    assert data not in repr(main.SearchItem(searchId="q", imageBase64=data))


@pytest.mark.parametrize("bad", [
    "not-encoded!", "data:image/jpeg;base64,AA==",
    photo(fmt="PNG"), photo(size=(769, 80)), base64.b64encode(b"bad").decode("ascii"),
    base64.b64encode(b"x" * (256*1024+1)).decode("ascii"),
])
def test_invalid_found_photo_keeps_one_valid_direction(captured, bad):
    response = rank({"imageBase64": photo()}, {"imageBase64": bad, "visualText": "지갑"})
    hit = response.json()["topCandidates"][0]
    assert hit["scores"]["image"] is None
    assert hit["scores"]["imageText"] == 1.0
    assert len(captured) == 1


def test_cached_upload_does_not_bypass_stricter_found_format(captured):
    png = photo(fmt="PNG")
    response = rank({"imageBase64": png}, {"imageBase64": png, "visualText": "지갑"})
    assert response.json()["modelVersion"].endswith("|roi-v1")
    scores = response.json()["topCandidates"][0]["scores"]
    assert scores["image"] is None
    assert scores["imageText"] == 1.0
    assert len(captured) == 1


def test_image_model_failure_is_not_zero_similarity(captured, monkeypatch):
    def broken(_):
        raise ValueError("private-model-error")

    monkeypatch.setattr(main.models._siglip, "encode_image", broken)
    response = rank({"imageBase64": photo(), "visualText": "검정"}, {"imageBase64": photo()})
    assert response.status_code == 200 and "private-model-error" not in response.text
    hit = response.json()["topCandidates"][0]
    assert hit["scores"]["image"] is None and hit["finalScore"] == 1.0


def test_validation_does_not_reflect_inputs(captured):
    data = photo()
    for body in [
        {"search": {"imageBase64": data}, "candidates": []},
        {"search": {"searchId": "q", "imageBase64": data},
         "candidates": [{"itemId": "a", "imageUrl": "https://example.com"}]},
        {"search": {"searchId": "q", "imageBase64": data},
         "candidates": [{"itemId": str(n)} for n in range(31)]},
    ]:
        response = client.post("/v1/rankings", json=body)
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid ranking request"}
    assert not captured


def test_request_limit_without_trusting_content_length():
    response = client.post("/v1/rankings", headers={"content-length": str(27*1024*1024)},
                           content=b"{}")
    assert response.status_code == 413
    response = client.post("/v1/rankings", content=(b"x" * 1024**2 for _ in range(27)))
    assert response.status_code == 413
