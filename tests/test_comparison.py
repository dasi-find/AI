import json

import numpy as np
import pytest
from PIL import Image

import main
from src.experiments.comparison import compare, evaluate, prepare
from src.experiments.vision import Features, Observation, photo_bytes

OBS = Features(colors=["남색"], shape=None, logo=None, pattern="별", details=["흠집"])


@pytest.fixture
def dataset(tmp_path):
    for folder, color in (("queries", "red"), ("candidates", "blue")):
        (tmp_path / folder).mkdir()
        Image.new("RGB", (10, 10), color).save(tmp_path / folder / "item.jpg")
    data = {
        "candidates": [
            {"itemId": "a", "imagePath": "candidates/item.jpg", "title": "지갑"},
            {"itemId": "b", "title": "지갑"},
            {"itemId": "empty"},
        ],
        "queries": [
            {
                "search": {
                    "searchId": "q",
                    "title": "지갑",
                    "imagePath": "queries/item.jpg",
                    "attributes": {"color": "검정"},
                    "locationText": "비공개",
                },
                "positiveIds": ["a"],
                "consent": True,
                "redacted": True,
            },
            {"search": {"searchId": "other", "title": "지갑"}, "positiveIds": []},
        ],
    }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def local(monkeypatch):
    seen = []
    one = np.array([1.0, 0.0])
    other = np.array([0.0, 1.0])
    monkeypatch.setattr(main.models, "text_embedding", lambda t: one)
    monkeypatch.setattr(main.models, "image_embedding", lambda ref: one)
    monkeypatch.setattr(main.models, "found_text_embedding", lambda t: one)
    monkeypatch.setattr(main.models, "found_image_embedding", lambda ref: one)

    def encode(text):
        seen.append(text)
        return one if "별" in text else other

    monkeypatch.setattr(main.models, "visual_text_embedding", encode)
    monkeypatch.setattr(main.models, "found_visual_text_embedding", encode)
    return seen


class Spy:
    def __init__(self):
        self.sent = []

    def analyze(self, photo, kind):
        self.sent.append((photo, kind))
        return Observation(status="completed", calls=1, features=OBS)


def test_only_visual_text_differs(dataset, local):
    data = prepare(dataset)
    before = data.model_dump()
    spy = Spy()
    result = compare(data, vision=spy)
    assert data.model_dump() == before
    assert spy.sent == [(photo_bytes(dataset.parent / "queries/item.jpg"), "ACTUAL")]
    assert local == ["검정, 지갑", "지갑", "검정, 지갑, 별, 흠집"]
    q, other = result["queries"]
    assert q["A"]["top5"] == ["b", "a"]
    assert q["B"]["top5"] == ["a", "b"]
    assert other["A"] == other["B"]
    assert other["A"]["recall5"] is None
    assert result["summary"]["overall"]["labeled"] == 1
    assert result["summary"]["overall"]["rankChanges"] == {"improved": 1}
    assert result["summary"]["calls"] == 1


@pytest.mark.parametrize("field", ["consent", "redacted"])
def test_unapproved_never_sent(dataset, local, field):
    data = prepare(dataset)
    setattr(data.queries[0], field, False)
    spy = Spy()
    result = compare(data, vision=spy)
    assert not spy.sent
    assert result["summary"]["statuses"] == {"no_photo": 1, "not_approved": 1}
    assert all(r["A"] == r["B"] for r in result["queries"])


def test_replay_and_multi_positive_recall(dataset, local):
    result = compare(prepare(dataset), replay={"q": OBS})
    assert result["summary"]["calls"] == 0
    assert result["summary"]["changed"]["queries"] == 1
    result = evaluate({"ids": list("abcdef"), "scores": [1] * 6}, ["a", "f"])
    assert result["recall5"] == 0.5


def test_image_model_failure_does_not_look_like_a_tie(dataset, local, monkeypatch):
    monkeypatch.setattr(main.models, "found_image_embedding", lambda _: None)
    spy = Spy()
    with pytest.raises(RuntimeError):
        compare(prepare(dataset), vision=spy)
    assert not spy.sent


def test_no_candidate_photo_no_extra_call(dataset, local):
    data = prepare(dataset)
    data.candidates[0].imagePath = None
    spy = Spy()
    compare(data, vision=spy)
    assert not spy.sent


@pytest.mark.parametrize("case", ["copy", "path", "remote", "inline", "duplicate", "unknown", "inactive"])
def test_reject_invalid_input(dataset, case):
    raw = json.loads(dataset.read_text())
    q = raw["queries"][0]
    if case == "copy":
        (dataset.parent / "queries/item.jpg").write_bytes(
            (dataset.parent / "candidates/item.jpg").read_bytes()
        )
    elif case == "path":
        q["search"]["imagePath"] = "queries/../candidates/item.jpg"
    elif case == "remote":
        q["search"]["imageUrl"] = "https://example.org/photo.jpg"
    elif case == "inline":
        q["search"]["imageBase64"] = "AA=="
    elif case == "duplicate":
        raw["queries"][1]["search"]["searchId"] = "q"
    elif case == "unknown":
        q["positiveIds"] = ["absent"]
    else:
        q["search"]["status"] = "CLOSED"
    dataset.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        prepare(dataset)


def test_replaced_photo_must_be_rechecked(dataset, local):
    data = prepare(dataset)
    Image.new("RGB", (10, 10), "green").save(dataset.parent / "queries/item.jpg")
    assert data._digest != prepare(dataset)._digest
    spy = Spy()
    with pytest.raises(ValueError):
        compare(data, vision=spy)
    assert not spy.sent


def test_live_cli_can_replay_reviewed_copy(monkeypatch, tmp_path, dataset, local):
    import sys

    from scripts import experiment8_vision as cli

    monkeypatch.chdir(tmp_path.parent)
    spy = Spy()
    monkeypatch.setattr(cli, "OpenAIVision", lambda *args: spy)
    report = tmp_path.parent / (tmp_path.name + ".local.json")
    args = ["experiment8_vision", str(dataset), "--output", str(report)]
    monkeypatch.setattr(sys, "argv", args + ["--live", "test-only"])
    cli.main()
    raw = json.loads(report.read_text())
    assert raw["summary"]["calls"] == 1
    assert "features" not in raw["queries"][0]["observation"]
    extracted = report.with_suffix(".observations.local.json")
    fields = json.loads(extracted.read_text())
    assert fields == {"q": OBS.model_dump()}
    fields["q"]["pattern"] = "무늬 없음"
    reviewed = tmp_path / "reviewed.local.json"
    reviewed.write_text(json.dumps(fields))
    monkeypatch.setattr(sys, "argv", args + ["--replay", str(reviewed)])
    cli.main()
    after = json.loads(report.read_text())
    assert after["summary"]["calls"] == 0
    assert after["queries"][0]["B"]["bestRank"] == 2
    assert len(spy.sent) == 1
