# Refind AI Matching Service

분실물과 습득물 후보의 텍스트, 이미지, 속성, 날짜, 위치를 비교해
먼저 확인할 후보를 추천하는 FastAPI 서비스입니다. 적합도는 유사성을 나타내는 참고 점수입니다.
최종 소유권은 보관 경찰관서에서 확인합니다.

## 어디서 시작하나요?

| 목적 | 위치 |
| --- | --- |
| 등록 전 수색카드 분석 | [텍스트 처리와 API](src/search_card_analysis.py) · [요청·응답 예시와 검증](tests/test_search_card_analysis.py) |
| 현재 순위 API와 점수 계산 | [main.py](main.py) |
| 모델 설정, 임베딩 재사용, 이미지와 문장 인코딩 | [모델 묶음](src/models/bundle.py) · [SigLIP2](src/models/siglip.py) |
| GPT Vision 특징 추출과 자체 순위 비교 | [실험 8 실행과 결과](docs/experiment8.md) · [OpenAI 연동](src/experiments/vision.py) · [비교 기준](src/experiments/comparison.py) |
| 초기 모델과 실험 1~4 | [노트북](notebooks/) |
| 실험 5~7 실행 코드, 저장된 결과 | [스크립트](scripts/) · [실험 결과](results/) |

등록 전 분석과 후보 순위 계산은 OpenAI 키 없이 동작합니다. GPT Vision은 별도의 로컬 실험에서만 명시적으로 실행합니다.

## 설치

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 테스트

```bash
pytest -q
```

단위 테스트는 모델을 내려받거나 유료 API를 호출하지 않습니다.
OpenAI SDK까지 테스트하려면 먼저 `python -m pip install -r requirements-vision.txt`를 실행하세요.
실제 순위 계산을 처음 실행할 때는 공개 모델 두 개를 내려받으므로 약 4GB 이상의 여유 공간이 필요합니다.

## API 실행

```bash
uvicorn main:app --reload --port 8001
```

- 상태 확인: `GET http://127.0.0.1:8001/health`
- 수색카드 분석: `POST http://127.0.0.1:8001/internal/v1/search-card-analyses`
- 후보 순위: `POST http://127.0.0.1:8001/v1/rankings`
- API 문서: `http://127.0.0.1:8001/docs`

BE를 실행할 때 `AI_ANALYSIS_BASE_URL=http://127.0.0.1:8001`로 설정합니다.
브라우저는 BE에 분석을 요청하고, BE가 분석 결과를 저장한 뒤 `analysisId`를 발급합니다.

현재 분석 방식인 `text-rules-v1`은 입력한 물품명과 특징에서 재질 표현을 찾아 제안하고
중복 색상과 공백을 정리합니다. 특징은 BE 저장 한도에 맞춰 UTF-16 기준 500단위씩
나누므로 표시할 때 순서대로 이어 붙입니다. 사진이 없으면 `images: []`로 요청합니다.
사진을 첨부해도 다운로드나 OCR을 수행하지 않으며 `ocrText`는 항상 `null`입니다.
형식이 잘못된 요청에는 원문을 포함하지 않는 HTTP 422 응답을 반환합니다.

등록 전 분석은 후보를 생성하지 않습니다. 순위 API에는 별도 후보 목록이 필요하며
요청 예시는 `sample_request.example.json`에서 확인할 수 있습니다.

## API와 모델 실험 구분하기

서비스는 [main.py](main.py)에서 실행합니다. [실험 실행 안내](scripts/README.md)에서
실험별 입력 데이터와 결과 위치를 확인할 수 있습니다.
로컬 API가 준비되면 다음 두 명령으로 60건의 예시 요청을 만들어 전송할 수 있습니다.

```bash
python -m scripts.build_sample_request
python -m scripts.smoke_test
```

`DATASET_DIR`에는 `all_items_60.jsonl`과 해당 사진이 있는 폴더를 지정합니다.
이 점검은 같은 물건을 검색과 후보에 함께 넣어 연결 상태를 확인하는 용도입니다.
전국 대상 정확도 평가에는 별도의 데이터가 필요합니다.
적합도는 확인 순서를 정하는 참고 점수이며 최종 소유권은 보관기관에서 확인합니다.

## 텍스트 필드 역할

- `description`: 사용자가 입력하거나 경찰청에서 제공한 원문
- `visualText`: 이미지와 비교하기 위해 정리한 외형 설명

순위 API 호출자가 `visualText`를 전달합니다. 실험 8에서는 규칙으로 만든 문장에 사진에서 추출한 특징을 추가해 비교합니다.
`visualText`는 BGE-M3 텍스트 점수에 중복 반영하지 않고 SigLIP2
이미지-텍스트 점수에만 사용합니다.

## 이미지-텍스트 비교 방향

가능한 입력에 따라 두 방향을 계산하고, 둘 다 있으면 평균을 사용합니다.

1. 수색카드 `visualText`와 후보 이미지
2. 수색카드 이미지와 후보 `visualText`

이미지나 `visualText`가 없거나 읽지 못하면 해당 점수만 제외하고 나머지
점수의 가중치를 자동으로 재정규화합니다.

기본 가중치는 다음과 같습니다.

```text
image       0.30
text        0.25
imageText   0.10
attribute   0.20
date        0.10
location    0.05
```

`imageText`는 상위 후보 검색을 돕는 보조 점수입니다.

## 문장 하나로 후보 이미지 순위화

비교할 이미지들을 한 폴더에 넣은 뒤 실행합니다.

```bash
PYTHONPATH=. python scripts/rank_images_by_text.py \
  --image-dir "/후보/이미지/폴더" \
  --text "금색 YSL 로고가 있는 검은색 퀼팅 가죽 카드지갑" \
  --top-k 10
```

전체 결과는 기본적으로 `results/text_to_image_ranking.json`에 저장됩니다.
`rawCosine`과 API에서 사용하는 0~1 범위의 `normalizedScore`를 함께
확인할 수 있습니다.
