"""로컬 후보 순위가 근접한 경우에만 사진 재비교를 실험한다."""
import argparse
import json
from pathlib import Path

from src.experiments.recheck import OpenAIRecheck, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", metavar="MODEL")
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--approve-all-redacted-photos", metavar="DATASET_HASH")
    parser.add_argument("--gap", type=float, default=.02)
    parser.add_argument("--max-calls", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/experiment9/report.local.json"))
    args = parser.parse_args()
    dest = args.output.resolve()
    if (not dest.name.endswith(".local.json") or dest.is_relative_to(args.dataset.resolve().parent)
            or (args.replay and dest == args.replay.resolve()) or ".cache" in dest.parts):
        parser.error("결과는 데이터 폴더 밖 별도 .local.json에 저장하세요.")
    if args.max_calls < 1 or not 0 < args.gap <= 1:
        parser.error("호출 한도는 양수, 점수 차이는 0 초과 1 이하로 입력하세요.")
    if args.live is not None and (not args.live.strip() or not args.approve_all_redacted_photos):
        parser.error("실제 호출에는 모델명과 모든 사진의 전송 승인·비식별 확인이 필요합니다.")
    try:
        dest.parent.mkdir(exist_ok=True, parents=True)
        report = run(
            args.dataset,
            provider=OpenAIRecheck(args.live) if args.live else None,
            approved_hash=args.approve_all_redacted_photos,
            replay=json.loads(args.replay.read_bytes()) if args.replay else None,
            gap=args.gap,
            max_calls=args.max_calls,
        )
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError):
        parser.error("실험 실패. 데이터와 승인 해시, 모델 설정 및 실호출 시 API 키를 확인하세요.")
    print("datasetHash", report["datasetHash"])
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if {"pending", "failed", "limit"}.intersection(report["summary"]["statuses"]):
        parser.exit(2, "미처리 사진이 있어 해당 순위는 유지했습니다. 상태를 확인하세요.\n")


if __name__ == "__main__":
    main()
