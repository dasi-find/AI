import io
import json
from pathlib import Path

import pytest

import build_sample_request as legacy_builder
import smoke_test as legacy_smoke
from scripts import build_sample_request as builder
from scripts import smoke_test as smoke


def test_commands_share_request_file_and_keep_old_entrypoints():
    assert legacy_builder.main is builder.main
    assert legacy_smoke.main is smoke.main
    root = Path(__file__).resolve().parents[1]
    assert builder.REQUEST_FILE == smoke.REQUEST_FILE == root / "sample_request_60.local.json"
    assert smoke.RESULT_FILE == root / "smoke_test_result.json"


def test_build_then_send_to_local_ranking_api(tmp_path, monkeypatch):
    items = [
        {
            "source_id": str(i),
            "sample_id": f"item-{i}",
            "item_name": "남색 카드지갑",
            "has_image": i == 0,
            "image_file": "wallet.jpg" if i == 0 else None,
        }
        for i in range(60)
    ]
    (tmp_path / "all_items_60.jsonl").write_text(
        "\n".join(json.dumps(item) for item in items), encoding="utf-8"
    )
    (tmp_path / "wallet.jpg").touch()
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    monkeypatch.setattr(builder, "load_dotenv", lambda _: None)
    request_file = tmp_path / "request.json"
    monkeypatch.setattr(builder, "REQUEST_FILE", request_file)
    monkeypatch.setattr(smoke, "REQUEST_FILE", request_file)
    monkeypatch.setattr(smoke, "RESULT_FILE", tmp_path / "result.json")
    result = {"totalRankedCount": 60, "topK": 5, "topCandidates": []}

    def local_response(request, timeout):
        assert request.full_url == "http://127.0.0.1:8001/v1/rankings"
        assert request.get_method() == "POST"
        body = json.loads(request.data)
        assert len(body["candidates"]) == 60
        assert body["search"]["title"] == "남색 카드지갑"
        assert body["search"]["imagePath"] == str((tmp_path / "wallet.jpg").resolve())
        assert body["candidates"][1]["imagePath"] is None
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(smoke.urllib.request, "urlopen", local_response)
    legacy_builder.main()
    legacy_smoke.main()
    assert json.loads(smoke.RESULT_FILE.read_text(encoding="utf-8")) == result


def test_missing_input_never_sends_a_request(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "REQUEST_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(smoke.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected POST"))
    with pytest.raises(FileNotFoundError):
        smoke.main()


def test_builder_does_not_overwrite_request_when_no_sample_photo(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    monkeypatch.setattr(builder, "load_dotenv", lambda _: None)
    output = tmp_path / "request.json"
    output.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(builder, "REQUEST_FILE", output)
    (tmp_path / "all_items_60.jsonl").write_text(
        "\n".join(json.dumps({"source_id": str(i)}) for i in range(60)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="사진"):
        builder.main()
    assert output.read_text(encoding="utf-8") == "{}"
