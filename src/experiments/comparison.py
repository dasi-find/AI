"""실험 8. 같은 RankingRequest에서 수색카드 외형 문장만 바꿔 비교한다."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool, StringConstraints

from main import FoundItem, RankingRequest, SearchItem, create_ranking, settings
from src.experiments.vision import Features, Observation, OpenAIVision, PhotoType, photo_bytes

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search: SearchItem
    positiveIds: list[Identifier]
    imageType: PhotoType = "ACTUAL"
    consent: StrictBool = False
    redacted: StrictBool = False
    _photo_digest: bytes | None = PrivateAttr(default=None)


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[FoundItem] = Field(min_length=1, max_length=100)
    queries: list[Query] = Field(min_length=1)
    _digest: str = PrivateAttr()


def _resolve(item: SearchItem | FoundItem, directory: Path) -> bytes | None:
    if item.imageUrl is not None or item.imageBase64 is not None or item.status.strip().upper() != "ACTIVE":
        raise ValueError("실험은 ACTIVE 상태의 로컬 파일만 사용합니다.")
    if item.imagePath is None:
        return None
    path = Path(item.imagePath)
    root = directory.parent.resolve()
    resolved = (root / path).resolve(strict=True)
    if path.is_absolute() or not resolved.is_relative_to(directory) or not resolved.is_file():
        raise ValueError("질의와 후보 사진 경로를 각 폴더 안으로 분리하세요.")
    item.imagePath = str(resolved)
    return hashlib.sha256(photo_bytes(resolved)).digest()


def prepare(path: Path) -> Dataset:
    """유효하지 않은 뒤쪽 질의가 있더라도 유료 호출 전에 전체 실험을 거부한다."""
    payload = path.read_bytes()
    dataset = Dataset.model_validate_json(payload)
    digest = hashlib.sha256(payload)
    root = path.resolve().parent
    item_ids = {item.itemId for item in dataset.candidates}
    query_ids = {q.search.searchId for q in dataset.queries}
    if (
        len(item_ids) != len(dataset.candidates)
        or len(query_ids) != len(dataset.queries)
        or any(not key.strip() for key in item_ids | query_ids)
    ):
        raise ValueError("질의와 후보에는 각각 중복되지 않는 ID가 필요합니다.")
    images = set()
    for item in dataset.candidates:
        fingerprint = _resolve(item, root / "candidates")
        if fingerprint:
            images.add(fingerprint)
            digest.update(fingerprint)
    for q in dataset.queries:
        if len(q.positiveIds) != len(set(q.positiveIds)) or not item_ids.issuperset(q.positiveIds):
            raise ValueError("정답 ID가 중복되었거나 후보에 없습니다.")
        fingerprint = _resolve(q.search, root / "queries")
        if fingerprint and fingerprint in images:
            raise ValueError("질의와 후보에 같은 사진이 있습니다.")
        if fingerprint:
            q._photo_digest = fingerprint
            digest.update(fingerprint)
    dataset._digest = digest.hexdigest()
    return dataset


def rule_text(item: SearchItem) -> str:
    if item.visualText and item.visualText.strip():
        return item.visualText.strip()
    return ", ".join(
        str(v).strip()
        for v in [
            item.attributes.get("color"),
            item.title,
            item.attributes.get("material"),
            item.attributes.get("brand"),
            item.description,
        ]
        if v and str(v).strip()
    )


def rank(search: SearchItem, candidates: list[FoundItem], text: str) -> dict:
    query = search.model_copy(update={"visualText": text or None})
    result = create_ranking(
        RankingRequest(search=query, candidates=candidates, topK=5, responseLimit=100)
    )
    ranked = result["topCandidates"]
    # API는 읽지 못한 사진을 생략한다. 비교 실험에서는 점수 누락을 동률로 기록하지 않는다.
    by_id = {row["itemId"]: row for row in ranked}
    for c in candidates:
        row = by_id[c.itemId]
        cross = row["imageTextDetails"]
        if (
            (c.imagePath and text and cross["searchTextToCandidateImage"] is None)
            or (query.imagePath and c.imagePath and row["scores"]["image"] is None)
            or (
                query.imagePath
                and (c.visualText or "").strip()
                and cross["searchImageToCandidateText"] is None
            )
        ):
            raise RuntimeError("사진 또는 외형 문장 비교 실패. 모델과 파일을 확인하세요.")
    valid = [r for r in ranked if any(v is not None for v in r["scores"].values())]
    return {
        "model": result["modelVersion"],
        "ids": [r["itemId"] for r in valid],
        "scores": [r["finalScore"] for r in valid],
    }


def evaluate(ranked: dict, positives: list[str]) -> dict:
    order = ranked["ids"]
    targets = set(positives)
    ranks = [n for n, key in enumerate(order, 1) if key in targets]
    return {
        "top5": order[:5],
        "scores": ranked["scores"][:5],
        "bestRank": min(ranks, default=None),
        "recall5": len(targets.intersection(order[:5])) / len(targets) if targets else None,
    }


def metrics(rows: list[dict]) -> dict:
    labeled = [r for r in rows if r["A"]["recall5"] is not None]
    out = {
        "queries": len(rows),
        "labeled": len(labeled),
        "withoutPositive": len(rows) - len(labeled),
    }
    for arm in ("A", "B"):
        out[arm] = {
            "top1Hits": sum(r[arm]["bestRank"] == 1 for r in labeled),
            "recall5": mean(r[arm]["recall5"] for r in labeled) if labeled else None,
        }
    changes = Counter()
    for r in labeled:
        a, b = (r[k]["bestRank"] or float("inf") for k in ("A", "B"))
        changes["improved" if b < a else "worsened" if b > a else "unchanged"] += 1
    out["rankChanges"] = dict(changes)
    return out


def observe(
    q: Query, vision: OpenAIVision | None, replay: dict[str, Features] | None
) -> Observation:
    if not q.search.imagePath:
        return Observation(status="no_photo")
    if replay is not None:
        features = replay.get(q.search.searchId)
        return Observation(status="replay" if features else "missing", features=features)
    if vision is None:
        return Observation(status="disabled")
    if not q.consent or not q.redacted:
        return Observation(status="not_approved")
    photo = photo_bytes(Path(q.search.imagePath))
    if hashlib.sha256(photo).digest() != q._photo_digest:
        raise ValueError("검증한 사진이 변경되어 분석을 중단합니다.")
    return vision.analyze(photo, q.imageType)


def compare(
    data: Dataset, *, vision: OpenAIVision | None = None, replay: dict[str, Features] | None = None
) -> dict:
    if vision and replay is not None:
        raise ValueError("실제 호출과 저장한 특징 재생은 분리하세요.")
    if replay is not None and set(replay) - {
        q.search.searchId for q in data.queries if q.search.imagePath
    }:
        raise ValueError("사진 질의와 일치하지 않는 특징 ID가 있습니다.")
    # 뒤쪽 질의에 로컬 모델 오류가 있더라도 미리 유료 분석을 시작하지 않는다.
    baselines = [rank(q.search, data.candidates, rule_text(q.search)) for q in data.queries]
    has_targets = any(c.imagePath for c in data.candidates) and settings.image_text_weight > 0
    rows = []
    for q, a in zip(data.queries, baselines, strict=True):
        search = q.search
        text = rule_text(search)
        if has_targets:
            obs = observe(q, vision, replay)
        else:
            obs = Observation(status="no_target_images_or_weight")
        parts = [text] if text else []
        if obs.features:
            parts += obs.features.phrases(
                q.imageType, include_color=not search.attributes.get("color")
            )
        enhanced = ", ".join(dict.fromkeys(parts))
        b = rank(search, data.candidates, enhanced) if enhanced != text else a
        rows.append(
            {
                "searchId": search.searchId,
                "hasPhoto": bool(search.imagePath),
                "observation": obs.model_dump(),
                "changed": enhanced != text,
                "A": evaluate(a, q.positiveIds),
                "B": evaluate(b, q.positiveIds),
            }
        )
    requests = [r["observation"] for r in rows if r["observation"]["calls"]]
    metered = [
        r for r in requests if r["inputTokens"] is not None and r["outputTokens"] is not None
    ]
    return {
        "rankingModel": baselines[0]["model"],
        "datasetHash": data._digest,
        "weights": {k: v for k, v in settings.model_dump().items() if k.endswith("_weight")},
        "candidates": len(data.candidates),
        "queries": rows,
        "summary": {
            "overall": metrics(rows),
            "photo": metrics([r for r in rows if r["hasPhoto"]]),
            "noPhoto": metrics([r for r in rows if not r["hasPhoto"]]),
            "changed": metrics([r for r in rows if r["changed"]]),
            "statuses": dict(Counter(r["observation"]["status"] for r in rows)),
            "calls": len(requests),
            "usage": {
                "unmeteredCalls": len(requests) - len(metered),
                "inputTokens": sum(r["inputTokens"] for r in metered),
                "outputTokens": sum(r["outputTokens"] for r in metered),
                "medianMs": median(r["elapsedMs"] for r in requests) if requests else None,
            },
        },
    }
