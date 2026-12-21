# 실험 8 · 사진에서 읽은 특징이 후보 순위를 바꾸는가

**현재 판단은 자체 순위 계산을 유지하고 GPT Vision 도입 여부는 실물 평가 뒤에 결정하는 것이다.** 합성 카드지갑에서 사진 설명을 추가하자 한 건의 정답이 2위에서 1위로 올라왔다. 상위 5개 안에 들어온 정답 수는 같았다.

## 결과와 범위

후보 8개는 두 색상과 네 무늬를 조합한 카드지갑 그림이다. 질의와 후보는 같은 도안을 사용하되 파일, 크기, 각도, 배경이 다르다. 사진이 있는 질의 중 절반에는 사용자가 색상을 입력했다고 설정했다. 후보와 정답표를 보지 않은 별도 GPT 세션이 질의 그림만 읽어 작성한 [외형 특징](../examples/demo_observations.json)을 재생했다. 순위 계산에는 실제 BGE-M3와 SigLIP2를 사용했다. 이번 실행에서 OpenAI API 호출은 0회였다. API로 선택한 모델의 정확도, 비용, 지연은 미측정이다.

| 평가 대상 | A 자체 처리 1위 | B 특징 추가 1위 | A 상위 5개 | B 상위 5개 |
| --- | ---: | ---: | ---: | ---: |
| 질의 그림 있음 | 6/8 | 7/8 | 8/8 | 8/8 |
| 그림 없이 기억한 특징만 입력 | 2/2 | 2/2 | 2/2 | 2/2 |
| 정답 있는 전체 질의 | 8/10 | 9/10 | 10/10 | 10/10 |

- **q06**의 정답은 검은 바탕에 원 장식이 있는 c5다. A에서는 남색 c1이 앞섰다. B에서는 c5가 0.889980, c1이 0.889792로 0.000188점 차이다. 장치와 입력에 따라 순서가 바뀔 수 있다.
- **q04**에서는 하늘색 세로줄이 있는 검은 지갑 c8보다 남색 지갑 c4가 두 방식 모두 앞섰다. 비슷한 어두운 색상의 오인 사례로 남긴다.
- **q11**은 우산을 잃어버린 상황이고 후보에 우산이 없다. 두 방식 모두 지갑에 순위를 매긴다. 정답 없는 질의는 재현율 집계에서 제외했다. 알림 정책을 실행하지 않아 오알림률은 계산하지 않았다.
- 같은 그림을 변형한 소규모 예제로 비교 절차를 검증했다. 실제 사용자가 기억으로 작성한 질의와 별도 촬영한 정답 사진을 모아야 전국 서비스 성능을 판단할 수 있다.

### 무엇을 고정했나

양쪽 모두 동일한 사진, 후보, 사용자 입력, 가중치, 동점 규칙으로 기존 순위 함수를 실행한다. 사용자가 쓴 외형 설명이 있으면 우선하고, 없으면 색상·제목·재질·브랜드·설명에서 만든 문장을 A에 쓴다. B는 사진에서 읽은 값을 수색카드의 `visualText`에만 더한다. 색상을 이미 입력했으면 제안 색상 배열은 덧붙이지 않는다. 참고 사진에서는 개별 흔적을 담는 `details`를 제외한다. 원래 입력과 후보는 유지한다.

이 차이는 수색카드 문장과 습득물 사진을 비교하는 한 방향에만 영향을 준다. 사진이 없는 카드와 후보 사진이 하나도 없는 실험은 자체 계산을 그대로 사용한다. 긴 문장은 모델의 토큰 한도에서 잘릴 수 있어 사진에 있는 구별점을 앞쪽에 짧게 적는다. 비교할 수 있는 점수가 전혀 없는 후보는 평가에서 뺀다. 사진 점수가 예기치 않게 누락되면 실험을 중단한다.

`recall5`는 각 질의에서 상위 다섯 후보에 포함된 정답 비율을 구한 뒤 평균한다. `bestRank`는 첫 정답의 순위다. `summary.photo`와 `summary.noPhoto`를 함께 확인한다. `summary.changed`는 외형 문장이 실제 바뀐 질의만 집계한다. 호출 실패 시 A를 재사용한 사례는 상태별 건수에 따로 표시한다.

## 다시 실행하기

[설치 안내](../README.md)에 따라 AI 폴더에서 가상환경을 활성화한다. 초기 모델 다운로드 외에는 아래 재생 과정에서 사진을 전송하지 않는다.

```bash
python -m scripts.make_vision_demo
DEVICE=cpu python -m scripts.experiment8_vision data/vision-demo/dataset.json --baseline
DEVICE=cpu python -m scripts.experiment8_vision data/vision-demo/dataset.json --replay examples/demo_observations.json
python -m scripts.replay_experiment7
```

결과 파일은 `results/experiment8/baseline.json`과 `results/experiment8/replay.json`이다. 각 질의의 순위, 점수, 사진 유무, 특징 출처, 요청 수와 사용량이 들어 있다. 실행별로 보관하려면 `--output results/experiment8/run01.json`처럼 파일명을 바꾼다. 같은 입력과 사진을 사용했는지 `datasetHash`로 확인한다.

검증 환경은 Python 3.12, CPU, torch 2.16.0, transformers 4.57.6, sentence-transformers 5.7.0이다. 모델 버전은 BAAI/bge-m3의 `5617a9f`, google/siglip2-base-patch16-224의 `75de2d5`다. 원래 develop의 예제 정답 순위와 정리 후 A의 순위는 모두 같았다.

실험 7은 [저장된 순위](../results/experiment7_visual_text/)에서 규칙 문구와 미리 작성한 LLM 문구를 비교한다. 30건 중 1위 적중은 15→18건, 상위 5개 적중은 28→28건이었다. 상위 5개에 새로 포함된 정답과 빠진 정답이 각각 한 건이었다. 실험 8과 달리 같은 행의 문장으로 사진을 찾는 과제이므로 두 실험의 수치를 합산하지 않는다.

## API로 직접 추출하기

1. `python -m pip install -r requirements-vision.txt`를 실행한다. [OpenAI API 키](https://platform.openai.com/api-keys)를 환경변수 또는 Git에서 제외된 `.env`의 `OPENAI_API_KEY`에만 설정한다.
2. 데이터와 전송 범위를 확인하고 [이미지 입력](https://developers.openai.com/api/docs/guides/images-vision/)과 [구조화된 출력](https://developers.openai.com/api/docs/guides/structured-outputs/)을 지원하는 모델을 지정한다. 아래 모델은 실험 예시다. 새 요청은 비용이 발생할 수 있다.
3. 아래 예시는 합성 질의 8장만 분석한다. `--max-calls` 생략 시 새 호출은 최대 1회다. 먼저 한 장만 확인하려면 1로 실행하고, 같은 모델로 이어서 실행하면 성공 결과를 재사용한다.

```bash
DEVICE=cpu python -m scripts.experiment8_vision data/vision-demo/dataset.json --live gpt-4.1-mini --max-calls 8
```

- `live.json`의 `statuses`에서 완료·재사용·거절·보류·호출 상한을 확인한다. `calls`는 이번 시도 수다. `usage`에 확인한 입력·출력 토큰 수와 요청 시간 중앙값을 기록한다. 사용량을 모르는 호출은 `unmeteredCalls`에 센다. 미처리 사진이 있거나 유효 비교가 없으면 결과를 남기고 종료 코드 2를 반환한다.
- 사진 내용, 사진 종류, 모델명, 프롬프트와 처리 버전을 기준으로 실험 폴더 안의 `.cache/photo-v1/`에서 재사용한다. 자동 재시도는 끈다. 시간 초과 등 처리 여부가 불확실한 경우 `.pending`을 남긴다. 재시도 전에 처리 이력과 과금 여부를 확인한다.
- 자동 추출값은 `live.observations.local.json`에 저장된다. 이를 `reviewed.local.json`으로 복사한 뒤 잘못된 특징을 고치고 아래 명령으로 다시 비교한다. 원래 파일은 같은 이름으로 다시 실행하면 갱신된다.

```bash
DEVICE=cpu python -m scripts.experiment8_vision data/vision-demo/dataset.json \
  --replay results/experiment8/reviewed.local.json --output results/experiment8/reviewed.json
```

## 실물 평가 준비

- 실험용 데이터는 `data/` 아래 별도 폴더에 둔다. 합성 데이터는 생성기를 실행하면 다시 작성된다. `dataset.json`에는 `candidates`와 `queries` 배열을 넣는다. 예시는 [생성 코드](../scripts/make_vision_demo.py)에서 확인할 수 있다.
- 기존 순위 API의 후보 형식과 `search` 형식을 쓴다. 활성 후보 1~100개와 카드당 대표 사진 최대 1장을 지원한다. 사진 경로는 각각 `candidates/`와 `queries/` 아래 상대 경로로 작성한다. 원격 주소와 양쪽에 중복된 사진을 거부한다. `positiveIds`에는 대응이 확인된 후보 ID를 쓰고, 정답이 없으면 빈 배열을 쓴다.
- 실물은 외부 처리에 동의한 뒤 사람이 얼굴, 연락처, 신분증·결제 정보 등을 가린 파일만 사용한다. 자동 가림 기능은 없다. 각 질의의 `consent`, `redacted`를 모두 확인한 경우에만 true로 기록한다. 동일 제품 참고 사진은 `imageType`을 `REFERENCE`로 설정한다. 외부에는 메타데이터를 제거한 수색카드 사진과 고정 지침만 전달하고, 습득물 사진과 분실 경로는 로컬에서 처리한다.
- 실험자별로 별도 폴더를 사용하고 원본, 사진 특징, 결과와 캐시를 Git에 올리지 않는다. 평가가 끝나면 보관 동의 범위에 맞춰 함께 정리한다.
- 다음 평가 목표는 독립 질의 60건 이상, 사진 있음·없음 각각 20건 이상이다. 정답표는 후보를 보기 전에 고정하고, 실제 사진과 참고 사진, 오답만 있는 상황, 후보 사진 누락을 나눠 기록한다. 순위 외에도 잘못 추출한 특징과 수정 시간, 호출 비용을 비교한다.
