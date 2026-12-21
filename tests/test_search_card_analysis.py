from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from main import app
from src.search_card_analysis import KST

client = TestClient(app)
PATH = "/internal/v1/search-card-analyses"


@pytest.fixture
def card():
    return {
        "category": "WALLET",
        "itemName": " 남색 카드지갑 ",
        "colors": [" 남색 ", "검정", "남색"],
        "brand": " ",
        "featureDescription": " 가죽 소재, 앞면에 은색 로고 ",
        "images": [],
        "lostDate": "2025-08-17",
        "lostStartTime": None,
        "lostEndTime": None,
        "lostLocation": {
            "placeName": "판교역",
            "address": "경기도 성남시 분당구",
            "latitude": 37.3947,
            "longitude": 127.1112,
            "description": None,
        },
    }


def test_plain_result_matches_backend_contract(card):
    response = client.post(PATH, json=card)
    assert response.status_code == 200
    assert response.json() == {
        "category": "WALLET",
        "itemName": "남색 카드지갑",
        "colors": ["남색", "검정"],
        "brand": None,
        "materials": ["가죽"],
        "ocrText": None,
        "features": ["가죽 소재, 앞면에 은색 로고"],
        "modelVersion": "text-rules-v1",
    }


@pytest.mark.parametrize("kind", ["ACTUAL", "REFERENCE"])
def test_images_never_leave_or_change_text_result(card, kind, monkeypatch):
    import httpx

    def unexpected_call(*args, **kwargs):
        pytest.fail("분석 중 외부 요청 발생")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", unexpected_call)
    baseline = client.post(PATH, json=card).json()
    image = {"imageId": 1, "imageUrl": "https://example.org/private?sig=demo", "imageType": kind}
    result = client.post(PATH, json={**card, "images": [image]})
    assert result.status_code == 200
    assert result.json() == baseline
    for images in [[image, image], [dict(image, imageType="UNKNOWN")], [dict(image, imageId=0)]]:
        error = client.post(PATH, json={**card, "images": images})
        assert error.status_code == 422
        assert "sig=demo" not in error.text
        assert "판교역" not in error.text


@pytest.mark.parametrize(
    ("description", "materials"),
    [
        ("은색 로고와 고무줄", []),
        ("가죽 같아요. 재질은 모르겠어요", []),
        ("가죽이 아닌 나일론 소재", []),
        ("인조 가죽 지갑, 금속 장식, 인조가죽", ["인조가죽", "금속"]),
        ("플라스틱 케이스", ["플라스틱"]),
    ],
)
def test_optional_input_and_material_suggestions(card, description, materials):
    card.update(
        colors=[], brand=" sample ", featureDescription=description,
        lostStartTime="00:00", lostEndTime="00:00:00",
    )
    result = client.post(PATH, json=card).json()
    assert result["materials"] == materials
    assert result["colors"] == []
    assert result["brand"] == "sample"
    assert result["features"] == [description]


@pytest.mark.parametrize("description", [
    "가" * 499 + "👜" * 750 + "끝",
    "가" * 499 + " 로고",
    "가" * 500 + " 로고",
])
def test_long_features_respect_java_string_limits(card, description):
    response = client.post(PATH, json={**card, "featureDescription": description})
    assert response.status_code == 200
    parts = response.json()["features"]
    assert "".join(parts) == description
    assert all(0 < len(part.encode("utf-16-le")) <= 1000 for part in parts)


def test_never_returns_whitespace_only_features(card):
    description = "앞" + " " * 1500 + "뒤"
    response = client.post(PATH, json={**card, "featureDescription": description})
    assert response.json()["features"] == ["앞 뒤"]


def test_validation_redacts_private_input_under_proxy_prefix(card):
    with TestClient(app, root_path="/ai") as proxied:
        response = proxied.post("/ai" + PATH, json={**card, "images": ["private"]})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid search card"}


@pytest.mark.parametrize(
    "invalid",
    [
        {"category": " "},
        {"itemName": "👜" * 51},
        {"colors": [" "]},
        {"colors": ["빨강"] * 11},
        {"featureDescription": " "},
        {"featureDescription": "가" * 2001},
        {"lostDate": (datetime.now(KST).date() + timedelta(days=1)).isoformat()},
        {"lostDate": 0},
        {"lostStartTime": "19:00:00", "lostEndTime": "15:00:00"},
        {"lostStartTime": "16:45:00Z"},
        {"lostLocation": None},
        {"images": None},
        {"images": [{"imageId": 1, "imageType": "ACTUAL", "imageUrl": "file:///test"}]},
    ],
)
def test_inconsistent_requests_fail_without_echoing_private_data(card, invalid):
    response = client.post(PATH, json={**card, **invalid})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid search card"}


def test_other_validation_responses_are_unchanged():
    response = client.post("/v1/rankings", json={})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
