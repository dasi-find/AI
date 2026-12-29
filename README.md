# Refind AI Matching Service

분실물과 습득물 후보의 텍스트, 이미지, 속성, 날짜, 위치를 비교해
먼저 확인할 후보를 추천하는 FastAPI 서비스입니다. 적합도는 유사성을 나타내는 참고 점수입니다.
최종 소유권은 보관 경찰관서에서 확인합니다.

## 어디서 시작하나요?

| 목적 | 위치 |
| --- | --- |
| 등록 전 수색카드 분석 | [텍스트 처리와 API](src/search_card_analysis.py) · [요청·응답 예시와 검증](tests/test_search_card_analysis.py) |
| 현재 순위 API와 점수 계산 | [main.py](main.py) |
| 비공개 사진 검증과 물건 영역 추출 | [사진 처리](src/models/inline_photo.py) · [계약 테스트](tests/test_inline_photos.py) |
| 비슷한 후보만 다시 비교하는 실험 | [실험 9](docs/experiment9.md) |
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

## 등록 후 사진 비교

BE의 선택 기능을 켜면 `POST /v1/rankings`의 `search`와 각 후보에 사진 한 장을 `imageBase64`로 담을 수 있습니다. 접두어가 없는 표준 Base64 문자열입니다. 이 요청에서는 `imageUrl`과 `imagePath`를 함께 사용할 수 없습니다. 원본 사진, 서명 URL, 키가 로그에 남지 않게 하고 내부 네트워크 또는 루프백에서만 실행합니다. 기존 로컬 실험용 파일 경로와 주소 입력 기능이 있으므로 서버를 인터넷에 직접 공개하지 않습니다.

| 범위 | 허용하는 입력 |
| --- | --- |
| 수색카드 | JPEG·PNG·WebP 단일 이미지, 최대 10 MiB, 2천만 픽셀 |
| 습득물 | DATA가 변환한 JPEG, 최대 256 KiB, 긴 변 768픽셀 |
| 요청 | 사진을 포함하면 후보 최대 30개, 순위 API 전체 본문은 최대 26 MiB |

사진 방향을 바로잡고 배경색이 일정하며 물건 한 개가 뚜렷할 때만 배경을 회색으로 바꾸고 여백을 줄입니다. 여러 물건이 있거나 경계가 불분명하면 사진 전체를 사용합니다. 이 처리는 얼굴과 개인정보를 가리지 않습니다. 사진이 손상되거나 모델을 쓸 수 없으면 해당 점수는 비워 두고 나머지 항목으로 계산합니다. 사진을 첨부한 요청의 모델 버전에는 `|roi-v1`이 붙습니다.

### 회원 탈퇴와 순위 계산 캐시

수색카드의 글, 외형 설명, 사진 경로와 사진, 해당 입력의 임베딩은 순위 요청 안에서만 사용합니다. 같은 카드를 다시 비교할 때는 수색카드의 임베딩을 새로 계산합니다. 회원이 탈퇴해도 이미 진행 중인 요청은 끝날 수 있습니다.

공용 습득물 후보의 임베딩만 요청 간에 재사용합니다. 후보의 본문과 외형 설명은 각각 최대 50,000건, 기존 실험용 사진 경로는 최대 10,000건을 입력값과 함께 캐시합니다. 인라인 후보 사진은 해시와 벡터만 최대 1,024건 보관합니다. 이전 버전의 메모리 캐시를 비우려면 교체 시 기존 AI 프로세스를 모두 종료합니다. 별도 실험 폴더의 사진과 응답 파일은 실험 담당자가 정리합니다.

사진 처리와 순위 계산은 자체 모델에서 실행됩니다. GPT 재비교는 별도 실험 명령에만 있습니다.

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
