import base64
import io
import json

import httpx
import pytest
from PIL import Image

from src.experiments.vision import Features, OpenAIVision, photo_bytes

OBSERVED = {
    "colors": ["남색"],
    "pattern": "빨간 띠",
    "shape": "직사각형",
    "logo": None,
    "details": ["오른쪽 흠집"],
}


def make_client(monkeypatch, tmp_path, handler):
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    service = OpenAIVision("test-model", tmp_path / "cache", 1)
    service.client.close()
    service.client = openai.OpenAI(
        max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    return service


def test_live_sdk_serialization_metadata_cache_and_limit(monkeypatch, tmp_path):
    path = tmp_path / "private-filename.jpg"
    exif = Image.Exif()
    exif[270] = "private-location"
    Image.new("RGB", (1500, 1000), "navy").save(path, exif=exif)
    requests = []

    def respond(request):
        requests.append(request)
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert not body["store"]
        assert body["text"]["format"]["strict"]
        assert "private-filename" not in str(body)
        (photo,) = body["input"][0]["content"]
        assert photo["type"] == "input_image"
        data = base64.b64decode(photo["image_url"].split(",")[1])
        assert b"private-location" not in data
        with Image.open(io.BytesIO(data)) as image:
            assert not image.getexif()
            assert max(image.size) == 768
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "model": "test-model-snapshot",
                "status": "completed",
                "created_at": 1234567890,
                "output": [
                    {
                        "type": "message",
                        "id": "msg_test",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": json.dumps(OBSERVED), "annotations": []}
                        ],
                    }
                ],
                "usage": {"input_tokens": 25, "output_tokens": 10, "total_tokens": 35},
            },
        )

    service = make_client(monkeypatch, tmp_path, respond)
    data = photo_bytes(path)
    result = service.analyze(data, "ACTUAL")
    assert result.features == Features(**OBSERVED)
    assert result.model == "test-model-snapshot"
    assert (result.inputTokens, result.outputTokens) == (25, 10)
    result = service.analyze(data, "ACTUAL")
    assert result.status == "cached" and result.calls == 0 and result.inputTokens is None
    assert service.analyze(data, "REFERENCE").status == "limit"
    assert service.analyze(b"other", "ACTUAL").status == "limit"
    assert len(requests) == 1
    assert "base64" not in next(service.folder.glob("*.json")).read_text()


@pytest.mark.parametrize("failure", ["timeout", "refused", "invalid"])
def test_ambiguous_or_invalid_not_repeated(monkeypatch, tmp_path, failure):
    calls = []

    def fail(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("private error", request=request)
        content = (
            {"type": "refusal", "refusal": "refused"}
            if failure == "refused"
            else {"type": "output_text", "text": '{"colors": []}', "annotations": []}
        )
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "model": "test",
                "created_at": 1234,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg",
                        "status": "completed",
                        "role": "assistant",
                        "content": [content],
                    }
                ],
            },
        )

    service = make_client(monkeypatch, tmp_path, fail)
    first = service.analyze(b"test", "ACTUAL")
    assert first.status == "failed" and first.features is None
    service.remaining = 1
    assert service.analyze(b"test", "ACTUAL").status == "pending"
    assert len(calls) == 1


def test_missing_key_fails_locally(monkeypatch, tmp_path):
    pytest.importorskip("openai")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIVision("test", tmp_path, 1)


def test_reference_and_contact_info():
    fields = Features(**OBSERVED).phrases("REFERENCE", include_color=False)
    assert "오른쪽 흠집" not in fields and "남색" not in fields and "빨간 띠" in fields
    with pytest.raises(ValueError):
        Features(**{**OBSERVED, "details": ["01012345678"]})


def test_transparent_pixels_are_flattened(tmp_path):
    path = tmp_path / "hidden.png"
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(path)
    with Image.open(io.BytesIO(photo_bytes(path))) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_auth_rejection_can_be_retried_next_run(monkeypatch, tmp_path):
    service = make_client(monkeypatch, tmp_path, lambda req: httpx.Response(401, json={}))
    result = service.analyze(b"test", "ACTUAL")
    assert result.status == "http_401"
    assert not list(service.folder.glob("*.pending"))
