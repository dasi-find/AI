import base64
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from src.experiments import recheck as rc


@pytest.fixture
def source(tmp_path, monkeypatch):
    rows = []
    for folder in ("queries", "candidates"):
        (tmp_path / folder).mkdir()
    for i, key in enumerate("abcdeq"):
        path = f"{'queries' if key == 'q' else 'candidates'}/{key}.jpg"
        tags = Image.Exif()
        tags[270] = "private-location"
        Image.new("RGB", (18, 16), (i * 40, 0, 0)).save(tmp_path / path, exif=tags)
        rows.append({"itemId": key, "imagePath": path})
    q = {"search": {"searchId": "query-id", "imagePath": rows.pop()["imagePath"],
                    "title": "private-caption"}, "positiveIds": ["b"],
         "consent": True, "redacted": True}
    data = tmp_path / "dataset.json"
    data.write_text(json.dumps({"candidates": rows, "queries": [q]}))
    monkeypatch.setattr(rc, "rank", lambda *_: {
        "ids": list("abcde"), "scores": [.90, .89, .86, .80, .74], "model": "test"
    })
    return data


class Spy:
    def __init__(self, order):
        self.order = order
        self.calls = []

    def compare(self, photos):
        self.calls.append(photos)
        return rc.Vote(order=self.order)


def run(source: Path, spy, **kwargs):
    return rc.run(source, provider=spy, approved_hash=rc.prepare(source)._digest, **kwargs)


def test_shortlist_and_replay(source):
    spy = Spy([2, 1, 4, 3])
    report = run(source, spy)
    assert len(spy.calls) == 1 and len(spy.calls[0]) == 5
    assert all(b"private-location" not in image for image in spy.calls[0])
    assert report["queries"][0]["after"] == list("badce")
    assert report["summary"]["hit1"] == [0, 1]
    assert "private-caption" not in str(report)
    replay = rc.run(source, replay=report)
    assert replay["queries"][0]["after"] == list("badce")
    assert replay["summary"]["calls"] == 0
    report["queries"][0]["selected"].reverse()
    with pytest.raises(ValueError):
        rc.run(source, replay=report)


@pytest.mark.parametrize("case", ["consent", "redacted", "candidate", "query", "boundary", "limit"])
def test_no_transmission(source, case):
    raw = json.loads(source.read_text())
    if case in ("consent", "redacted"):
        raw["queries"][0][case] = False
    if case == "candidate":
        del raw["candidates"][3]["imagePath"]
    if case == "query":
        del raw["queries"][0]["search"]["imagePath"]
    source.write_text(json.dumps(raw))
    spy = Spy([2, 1, 3, 4])
    result = run(source, spy, gap=.01 if case == "boundary" else .02,
                 max_calls=0 if case == "limit" else 1)
    assert not spy.calls
    assert result["queries"][0]["after"] == list("abcde")


def test_unapproved_candidates_and_changed_data(source):
    spy = Spy([2, 1, 4, 3])
    digest = rc.prepare(source)._digest
    with pytest.raises(ValueError):
        rc.run(source, provider=spy)
    Image.new("RGB", (20, 20), "green").save(source.parent / "candidates/b.jpg")
    with pytest.raises(ValueError):
        rc.run(source, provider=spy, approved_hash=digest)
    assert not spy.calls


@pytest.mark.parametrize("vote", [[], [2, 2, 3, 4], [2, 1], [1, 2, 3, 5]])
def test_invalid_or_abstention_leaves_local_order(source, vote):
    result = run(source, Spy(vote))
    assert result["queries"][0]["after"] == list("abcde")


def test_no_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        rc.OpenAIRecheck("test")


def test_offline_sdk_serialization_and_retry_guard(source, monkeypatch):
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    requests = []

    def respond(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body["store"] is False and "private-caption" not in str(body)
        assert "query-id" not in str(body)
        photos = body["input"][0]["content"]
        assert len(photos) == 5
        for part in photos:
            assert b"private-location" not in base64.b64decode(part["image_url"].split(",")[1])
        raise httpx.ReadTimeout("private request", request=request)

    provider = rc.OpenAIRecheck("test-model")
    provider.client.close()
    provider.client = openai.OpenAI(
        max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    report = run(source, provider)
    assert report["queries"][0]["status"] == "failed"
    assert run(source, provider)["queries"][0]["status"] == "pending"
    assert len(requests) == 1
