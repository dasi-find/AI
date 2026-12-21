"""로컬에서 실행 중인 순위 API의 입력과 결과를 확인합니다."""

import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUEST_FILE = ROOT / "sample_request_60.local.json"
RESULT_FILE = ROOT / "smoke_test_result.json"
API_URL = "http://127.0.0.1:8001/v1/rankings"


def main() -> None:
    data = json.loads(REQUEST_FILE.read_text(encoding="utf-8"))
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)

    print("=" * 60)
    print("Smoke Test")
    print("=" * 60)
    print("전체 Ranking:", result["totalRankedCount"])
    print("Top-K:", result["topK"])
    print("\n===== Top Candidates =====")
    for candidate in result["topCandidates"]:
        print(f'\n{candidate["displayRank"]}위')
        print("itemId:", candidate["itemId"])
        print("finalScore:", candidate["finalScore"])
        print("reasons:")
        for reason in candidate["reasons"]:
            print(" -", reason)

    RESULT_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
