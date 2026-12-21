# AI 실험과 실행 도구

실험 1~4는 노트북에서, 나머지 명령은 [설치 안내](../README.md#설치)에 따라 가상 환경을 활성화한 뒤 **AI 저장소 최상위 폴더**에서 실행합니다. 모델을 처음 불러올 때는 다운로드가 필요할 수 있습니다.

## 실험 1~4 · 같은 지갑 사진 찾기

아래 노트북을 열고 입력 사진을 준비한 뒤 위에서부터 셀을 실행하세요. SigLIP2와 DINOv2의 비교 결과가 셀 아래에 표시됩니다. 기본 사진 경로는 Colab의 `/content/`입니다. 로컬에서 실행한다면 사진을 불러오는 셀의 경로를 바꾸세요.

| 실험 | 준비할 사진 | 확인할 결과 |
| --- | --- | --- |
| [1. 촬영 각도](../notebooks/experiment1_same_wallet_angle.ipynb) | `민준지갑_01.jpg`부터 `민준지갑_05.jpg`까지 | 각도에 따른 유사도 |
| [2. 지갑 두 개](../notebooks/experiment2_two_wallet_retrieval.ipynb) | 실험 1 사진과 같은 방식으로 번호를 붙인 `병주지갑` 사진 5장 추가 | 같은 지갑 사진의 순위 |
| [3. 지갑 네 개](../notebooks/experiment3_four_wallet_retrieval.ipynb) | `*지갑_*.jpg` 형식의 원본 사진 4세트. 예시 검색에 `민준지갑_01.jpg` 사용 | 1위 정답률과 상위 후보에서 찾은 정답 비율 |
| [4. 원본과 잘라낸 사진](../notebooks/experiment4_original_vs_crop.ipynb) | `성현지갑_03.jpg`를 포함한 원본과 파일명 앞에 `crop_`을 붙인 사진을 한 폴더에 준비 | 배경을 잘라내기 전후의 검색 성능 |

실험 4의 사진을 직접 자르려면 화면을 사용할 수 있는 환경에서 아래 명령을 실행하세요. `wallet_dataset/*.jpg`에서 지갑을 드래그하고 Enter를 누르면 여백 10%를 더해 `wallet_dataset_crop/crop_원본파일명.jpg`로 저장합니다.

```bash
python -m pip install opencv-python
python -m scripts.manual_crop
```

## 실험 5~7 · 사진과 설명으로 서로 찾기

아래 예시는 기존 [실험 결과](../results/)를 덮어쓰지 않도록 `--output-dir`을 로컬 `data/runs/` 아래로 지정합니다. 같은 폴더로 다시 실행하면 같은 이름의 CSV를 덮어씁니다. 원본 사진과 개별 물품 정보가 들어간 결과는 로컬에만 보관하세요.

| 실험 | 비교 대상 | 먼저 볼 파일 | 기본 저장 폴더 |
| --- | --- | --- | --- |
| 5 | 지갑 사진과 코드에 있는 설명 10개 | `text_to_image_results.csv`, `image_to_text_results.csv`, `similarity_matrix.csv` | `results/experiment5_cross_modal/` |
| 6 | 경찰청 자료의 `item_name`, `title`, `text_for_embedding` | `summary.csv`에서 필드별 결과 확인 | `results/experiment6_police_cross_modal/` |
| 7 | 물품명, 규칙으로 만든 설명, 미리 작성한 LLM 설명 | `summary.csv`에서 전체 후보와 같은 분류의 후보 비교, `text_variants.csv`에서 설명 확인 | `results/experiment7_visual_text/` |

**실험 5**에는 실험 2의 사진 10장을 `data/wallets/` 바로 아래에 넣으세요. 파일명에 `민준` 또는 `병주`가 있어야 하며 두 지갑의 사진 수가 같아야 결과를 올바르게 해석할 수 있습니다.

```bash
python -m scripts.experiment5_siglip2_cross_modal \
  --image-dir data/wallets --output-dir data/runs/experiment5
```

**실험 6과 7**에는 `all_items_60.jsonl`과 이 파일의 `image_file`이 가리키는 사진이 필요합니다. 두 실험은 사진이 있는 항목만 평가합니다. 실험 7은 추가로 각 평가 대상의 `sample_id`와 `llm_visual_text` 열을 담은 CSV를 읽습니다. 아래 경로는 준비한 자료 위치에 맞게 바꾸세요.

```bash
export DATASET_DIR="$PWD/data/seongnam_30_30_v1"
python -m scripts.experiment6_siglip2_police_cross_modal \
  --dataset-dir "$DATASET_DIR" --output-dir data/runs/experiment6
python -m scripts.experiment7_siglip2_visual_text \
  --dataset-dir "$DATASET_DIR" --llm-text-csv data/llm_visual_text.csv \
  --output-dir data/runs/experiment7
```

실험 8은 [별도 작업 PR #5](https://github.com/dasi-find/AI/pull/5)에서 확인할 수 있습니다.

## 모델 점수와 순위 간단히 확인하기

앞의 두 명령은 한 쌍의 비교 결과를 터미널에 표시합니다. 세 번째 명령은 상위 5개를 표시하고 전체 순위를 `results/text_to_image_ranking.json`에 저장합니다. 마지막 명령은 실험 5와 같은 사진 10장으로 서비스의 SigLIP2 인코더를 평가하고 `data/runs/v1/summary.csv`에 요약을 남깁니다.

```bash
python -m scripts.smoke_image_image \
  --query data/wallets/민준지갑_01.jpg --candidate data/wallets/병주지갑_01.jpg
python -m scripts.smoke_cross_modal \
  --image data/wallets/민준지갑_01.jpg --text "금색 로고가 있는 검은 카드지갑"
python -m scripts.rank_images_by_text \
  --image-dir data/wallets --text "금색 로고가 있는 검은 카드지갑" --top-k 5
python -m scripts.eval_cross_modal_v1 \
  --image-dir data/wallets --output-dir data/runs/v1
```

## 후보 60건으로 API 동작 확인하기

1. 첫 번째 터미널에서 `uvicorn main:app --port 8001`로 서버를 실행해 둡니다.
2. 두 번째 터미널에서 같은 가상 환경을 활성화합니다. 위의 `export DATASET_DIR=...`를 실행하거나 AI 루트의 `.env`에 `DATASET_DIR`을 설정합니다.
3. 아래 두 명령을 차례로 실행합니다. JSONL은 정확히 60건이어야 하며 사진이 있는 항목이 하나 이상 필요합니다. 사진 경로가 지정된 파일이 실제로 존재하는지 확인하세요.

```bash
python -m scripts.build_sample_request
python -m scripts.smoke_test
```

AI 루트에 요청 파일 `sample_request_60.local.json`과 응답 파일 `smoke_test_result.json`이 생성됩니다. 첫 번째 사진이 있는 물품을 검색물로 쓰고 같은 물품도 후보에 포함하므로 이 결과는 API 동작 확인용입니다.
