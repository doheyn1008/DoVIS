# DoVIS 단일언어 Transformer

네 언어 모델을 독립적으로 처음부터 학습시키고, 이미지와 상대가 실제 생성한 발화를 통해 외국어를 배우는 과정을 연구하기 위한 별도 디렉터리입니다. [연구 설계](docs/research-plan.md)에 능력 평가, 언어 오염 통제, 규모 확대와 Reboot 자원 가정을 정리했습니다. [H1 v2 후속 개발 설계](../h1-followup/README.md)는 별도 트랙입니다.

이 디렉터리에는 무작위 초기화 Decoder-only 모델, 네 규모의 프로파일, 로컬 말뭉치 manifest 검증기, 단일언어 토크나이저 입력 추출기, 합성 토큰 자원 벤치마크가 있습니다. 실제 말뭉치 수집·언어 판별·토크나이저 학습·L1 본학습·L2 상호작용은 후속 구현 단계입니다.

## 로컬 검증

`experiments/monolingual-transformer`에서 실행합니다. 프로파일과 말뭉치 감사에는 Python 3.11 이상과 표준 라이브러리가 필요합니다. 모델·벤치마크 테스트에는 기존 DoVIS CI와 같은 PyTorch 환경을 사용합니다.

```bash
export PYTHONPATH="$PWD/src"
python -m dovis_lm profiles
python -m unittest discover -s tests -v
```

## 검토 완료 말뭉치 manifest

`python -m dovis_lm audit-corpus /data/corpus/manifest.json`은 지정한 로컬 파일을 읽고 결과를 JSON으로 출력합니다. 원본 바이트와 SHA256, 선언된 언어, 허용 분할, 문서 ID, 정확 정규화 중복과 문서 계열의 언어·분할 교집합을 확인합니다. 언어 판별 정확도, 근중복 및 권리 심사는 자료 준비 단계에서 별도 증거를 남깁니다.

manifest의 `schema_version`은 1입니다. `sources`의 각 항목은 `id`, 출처 `reference`, `license`, `rights_review: "approved"`, `allowed_splits`를 갖습니다. `shards`의 각 항목은 manifest 기준 상대 `path`, `source_id`, `language` (`ko`, `ja`, `en`, `es`), `split` (`train`, `dev`, `test`), SHA256 소문자 64자리인 `sha256`, `language_review: "approved"`를 갖습니다.

shard는 UTF-8 JSONL입니다. 한 줄마다 `id`, `family`, `language`, `text`가 들어갑니다. 같은 출처 문서나 파생 대화에서 나온 기록에는 동일한 `family`를 씁니다. 감사에 사용될 원문과 승인 manifest는 학습 실행과 별도 경로에 둡니다.

```bash
python -m dovis_lm prepare-tokenizer /data/corpus/manifest.json \
  --language ko --output /data/tokenizer-inputs/ko-v1
```

검토된 한국어 학습 shard의 텍스트를 한 문서씩 한 줄로 정리합니다. 선택한 원본을 다시 해시로 확인하고 `input.txt`와 출처·파일 SHA256을 포함한 `receipt.json`을 새 디렉터리에 저장합니다. 네 언어마다 별도 출력 경로를 사용합니다.

## Reboot 1,000만 합성 토큰 벤치마크

아래 명령은 준비된 환경에서 나중에 실행하는 예입니다. GPU 배정을 명시하고 합성 토큰만 사용합니다. 출력은 매번 새 이름을 사용합니다. CUDA 초기화 전에 결정성 설정을 적용합니다.

```bash
export PYTHONPATH="$PWD/src"
gpu-run --gpus 1 --time 00:15:00 \
  env PYTHONPATH="$PYTHONPATH" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m dovis_lm benchmark --profile 10m --device cuda --allocated-gpu \
  --precision fp16 --context 512 --batch 1 --accumulate 16 \
  --warmup 50 --steps 200 \
  --output "$HOME/dovis-results/monolingual-transformer/10m-512-$(date +%Y%m%d-%H%M%S).json"
```

보고서에 warm-up 이후 토큰/초, 실제 optimizer 업데이트 수, 유한 손실·파라미터 여부, 최대 allocated·reserved 메모리, 장치·라이브러리·소스 해시를 남깁니다. 입력은 합성 토큰이며 warm-up·코퍼스 I/O·모델 평가는 측정 범위에서 제외합니다. 문맥 256·1,024에서도 같은 토큰/스텝을 맞추려면 accumulation을 각각 32·8로 지정하고 별도 출력에 저장합니다.
