"""실험 7의 저장된 텍스트→사진 순위를 재집계한다. GPT Vision 호출은 없다."""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "experiment7_visual_text"


def positive_ranks(path: Path) -> dict[str, int]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"query_id", "candidate_id", "rank", "correct"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} 필수 열 누락")
        for row in reader:
            query = (row["query_id"] or "").strip()
            candidate = (row["candidate_id"] or "").strip()
            pool = rows.setdefault(query, {})
            if not query or not candidate or candidate in pool:
                raise ValueError(f"{path.name} 식별자 누락 또는 후보 중복")
            if row["correct"] != str(query == candidate):
                raise ValueError(f"{path.name} {query} 정답 표시 오류")
            pool[candidate] = int(row["rank"] or "")

    # 실험 7은 같은 표본 전체를 양쪽에 쓰며 같은 ID의 사진만 정답이다.
    if not rows or any(pool.keys() != rows.keys() for pool in rows.values()):
        raise ValueError(f"{path.name} 전체 후보 집합 불일치")
    expected = set(range(1, len(rows) + 1))
    if any(set(pool.values()) != expected for pool in rows.values()):
        raise ValueError(f"{path.name} 순위 누락 또는 중복")
    return {query: pool[query] for query, pool in rows.items()}


def replay(directory: Path = RESULTS) -> dict:
    rule, llm = (
        positive_ranks(directory / f"{variant}_visual_text_text_to_image_global.csv")
        for variant in ("rule", "llm")
    )
    if rule.keys() != llm.keys():
        raise ValueError("두 실험의 질의 집합 불일치")
    pairs = [(rule[q], llm[q]) for q in rule]
    report = {
        "source": "실험 7 저장 순위 재집계 · 규칙 문구 → 사전 작성 LLM 문구 (GPT Vision 실측 아님)",
        "queries": len(pairs),
        "rank": {
            "improved": sum(a > b for a, b in pairs),
            "unchanged": sum(a == b for a, b in pairs),
            "worsened": sum(a < b for a, b in pairs),
        },
    }
    for k in (1, 5):
        gained = sum(b <= k < a for a, b in pairs)
        lost = sum(a <= k < b for a, b in pairs)
        report[f"top{k}"] = {
            "rule": sum(a <= k for a, _ in pairs),
            "llm": sum(b <= k for _, b in pairs),
            "gained": gained,
            "lost": lost,
            "net": gained - lost,
        }
    return report


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2))
