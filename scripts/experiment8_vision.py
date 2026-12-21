"""기존 순위 계산에 사진 특징을 추가했을 때의 차이를 평가한다."""

import argparse
import hashlib
import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.experiments.comparison import compare, prepare
from src.experiments.vision import VERSION, Features, OpenAIVision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="실험 데이터 JSON")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="자체 순위 계산만 검증")
    mode.add_argument("--replay", type=Path, help="저장하거나 사람이 확인한 특징 JSON")
    mode.add_argument("--live", metavar="MODEL", help="동의·비식별 확인한 질의 사진을 실제 분석")
    parser.add_argument("--max-calls", type=int, default=1, help="새 요청 상한. 기본 1회")
    parser.add_argument(
        "--output", type=Path, help="결과 파일. 기본 results/experiment8/<mode>.json"
    )
    args = parser.parse_args()
    if args.max_calls < 1:
        parser.error("호출 상한은 양수여야 합니다.")
    if args.live is not None and not args.live.strip():
        parser.error("실제 호출에 사용할 모델을 지정하세요.")
    name = "live" if args.live else "replay" if args.replay else "baseline"
    output = args.output or Path(f"results/experiment8/{name}.json")
    target = output.resolve()
    if (
        target.suffix != ".json"
        or target.is_relative_to(args.dataset.resolve().parent)
        or (args.replay and target == args.replay.resolve())
        or ".cache" in target.parts
    ):
        parser.error("결과는 데이터 폴더 밖의 별도 JSON 파일로 저장하세요.")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        dataset = prepare(args.dataset)
        replay = None
        vision = None
        if args.replay:
            replay = TypeAdapter(dict[str, Features]).validate_json(args.replay.read_bytes())
        if args.live:
            vision = OpenAIVision(
                args.live, args.dataset.resolve().parent / ".cache" / VERSION, args.max_calls
            )
        report = compare(dataset, vision=vision, replay=replay)
    except ValidationError as exc:
        parser.error(f"입력 형식 오류. 필드 {exc.errors(include_input=False)[0]['loc']}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    report.update(mode=name, visionModel=args.live, extractionVersion=VERSION)
    if args.replay:
        report["replayHash"] = hashlib.sha256(args.replay.read_bytes()).hexdigest()
    observations = {}
    for row in report["queries"]:
        features = row["observation"].pop("features")
        if features is not None:
            observations[row["searchId"]] = features
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.live and observations:
        review = output.with_suffix(".observations.local.json")
        review.write_text(
            json.dumps(observations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"자동 추출값 → {review} (수정할 때는 별도 사본을 사용하세요.)")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"{name} → {output}")
    statuses = report["summary"]["statuses"]
    if not args.baseline and not report["summary"]["changed"]["queries"]:
        parser.exit(
            2, "사진 특징으로 외형 문장이 바뀐 질의가 없습니다. 상태별 건수를 확인하세요.\n"
        )
    if any(
        s in {"pending", "failed", "limit", "missing"} or s.startswith("http_") for s in statuses
    ):
        parser.exit(2, "미처리 사진이 포함된 부분 결과입니다. 호출 상태를 확인하세요.\n")


if __name__ == "__main__":
    main()
