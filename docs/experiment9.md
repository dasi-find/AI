# 실험 9 · 점수가 비슷한 후보만 사진으로 재비교

수색카드와 여러 후보 사진을 함께 보면 자체 AI가 구분하기 어려운 물건을 더 잘 구분할 수 있는지 확인한다. 등록 시 특징만 추출하는 [실험 8](experiment8.md)과 구분한다. 실험 전용 명령이며 서비스와 알림 순위에는 영향을 주지 않는다.

## 무료 사전 점검

AI 디렉터리에서 가상환경을 활성화하고 실행한다. 모델은 처음에 로컬 캐시가 필요하다. 합성 예시로 점수 차이와 전송 대상만 확인한다.

```bash
python -m scripts.make_vision_demo
DEVICE=cpu HF_HUB_OFFLINE=1 python -m scripts.experiment9_recheck \
  data/vision-demo/dataset.json --dry-run --output results/experiment9/preview.local.json
```

- [실험 8의 로컬 입력 형식](experiment8.md)을 그대로 사용한다. 수색카드 사진은 `queries/`, 후보 사진은 `candidates/` 안에 둔다. URL과 인라인 사진은 허용하지 않는다. 식별자는 개인정보가 없는 실험용 코드로 작성한다.
- 자체 점수 1위와 2위의 차이가 0.02 미만인 경우에만 상위 최대 4개를 비교한다. 0~1 척도에서의 탐색 기준이며 `--gap`으로 조정한다. 후보가 두 개 미만이거나 질의·선택 후보 중 한 장이라도 사진이 없으면 건너뛴다.
- 질의별 `consent`와 `redacted`가 모두 true여야 한다. 사용자의 외부 분석 동의와 별개로 후보 사진도 전송 권한과 비식별 처리를 직접 확인해야 한다. 검토되지 않은 실물 사진과 공공 데이터는 전송하지 않는다. 얼굴, 신분증, 연락처, 카드 번호, 배경의 민감 정보는 사람이 먼저 가린다.
- `datasetHash`는 사진 내용과 입력 파일을 함께 식별한다. 검토 후 변경하면 이전 승인을 재사용할 수 없다. 사진이 달라지면 새 폴더에서 다시 검토한다.

## 선택적 유료 실험

사전 점검으로 모든 사진을 확인하고 전송할 권한이 있을 때만 사용한다. `requirements-vision.txt`를 설치하고 비공개 환경의 `OPENAI_API_KEY`를 설정한다. 이미지와 구조화 출력을 지원하는 모델명을 `MODEL`에, 검토한 입력 전체의 해시를 `REVIEWED_HASH`에 넣은 경우의 예시다.

```bash
DEVICE=cpu python -m scripts.experiment9_recheck data/reviewed/dataset.json \
  --live "$MODEL" --approve-all-redacted-photos "$REVIEWED_HASH" \
  --max-calls 1 --output results/experiment9/live.local.json
```

새 요청은 실행당 기본 한 번이다. 한 번에 질의 한 장과 후보 최대 네 장을 긴 변 768픽셀 이하 JPEG로 다시 인코딩하고 메타데이터를 없앤 뒤 보낸다. 지시문과 사진만 전송하고 검색어, 물품명, 장소, ID, 파일명과 정답표는 보내지 않는다. `store=False`, 낮은 이미지 세부 수준과 최대 256 출력 토큰을 지정한다. 비용은 모델과 입력량에 따라 달라진다.

모델은 제시한 순서의 후보 번호만 반환한다. 근거 부족으로 보류하거나 순위에 누락·중복이 있거나 요청이 실패하면 자체 순위를 유지한다. 선택한 후보 뒤의 순서는 유지한다. 점수나 소유권을 새로 산정하지 않는다. 성공한 호출은 데이터 폴더의 `.cache/recheck-v1/`에 번호만 저장한다. 결과가 불분명하면 `.pending`을 남기고 재호출을 막는다. 호출 기록과 과금 여부를 확인하기 전에는 이를 지우지 않는다. `failed`, `pending`, `limit`이 있으면 부분 결과 저장 후 종료 코드 2를 반환한다.

## 저장 결과 재생과 검증

```bash
DEVICE=cpu HF_HUB_OFFLINE=1 python -m scripts.experiment9_recheck data/reviewed/dataset.json \
  --replay results/experiment9/live.local.json --output results/experiment9/replay.local.json
python -m pytest -q tests/test_recheck.py
```

재생은 같은 입력, 점수 차이 기준과 상위 후보 순서를 확인하고 외부 호출 없이 진행한다. `summary.hit1`은 정답이 있는 `labeled`개 질의의 재비교 전후 1위 적중 건수다. `calls`는 이번 실행의 새 호출 시도 수이며 토큰 수에는 응답에서 확인한 사용량만 포함한다. 사진, 결과 및 캐시는 Git에 추가하지 않는다. 같은 물품의 여러 각도는 독립 표본으로 세지 않는다. 예상되는 오알림은 실제 알림 정책으로 별도 검증한다.
