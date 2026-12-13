# DoVIS 단일언어 Transformer

서로 다른 모국어를 가진 두 사람이 대화하며 서로의 언어를 배우는 과정을 AI로 모사하는 별도 연구 트랙입니다. 네 언어 모델을 독립적으로 처음부터 학습시키고, 이후 두 모델이 질문·응답·추측·설명·정정을 주고받으며 양쪽에서 적응하도록 설계합니다. 그림 선택과 고정 상대 실험은 초기 기술 검증입니다. 모국어 대화 평가에 따라 초기 네 프로파일보다 큰 후보도 검토합니다. [연구 설계](docs/research-plan.md)

이 디렉터리에는 무작위 초기화 Decoder-only 모델, 네 초기 프로파일, 권리 검수 기반 말뭉치 준비, 단일언어 토크나이저 학습, 체크포인트별 능력 평가, 양방향 자유 대화·적응 도구가 있습니다. 연구용 release와 GPU 실행에는 별도로 검수하고 고정한 입력이 필요합니다. [차세대 연구 실행 안내](docs/language-study.md) · [H1 v2 결과 기록](https://github.com/doheyn1008/DoVIS/pull/13)

## 로컬 검증

`experiments/monolingual-transformer`에서 실행합니다. 프로파일과 말뭉치 감사에는 Python 3.11 이상과 표준 라이브러리가 필요합니다. 모델·벤치마크 테스트에는 기존 DoVIS CI와 같은 PyTorch 환경을 사용합니다.

```bash
export PYTHONPATH="$PWD/src"
python -m dovis_lm profiles
python -m unittest discover -s tests -v
```

## 검토 완료 말뭉치 manifest

`python -m dovis_lm audit-corpus /data/corpus/manifest.json`은 SHA256, 선언 언어, 허용 분할, 문서 ID, 정규화한 정확 중복과 계열 분리를 검사합니다. 이 명령에서 `--language-reference`를 생략하면 JSON에 `language_content_check: "not_run"`이 기록됩니다. 토크나이저 입력 구축에는 본문 검사가 필수입니다.

manifest의 `schema_version`은 1입니다. `sources`의 각 항목은 `id`, 출처 `reference`, `license`, `rights_review: "approved"`, `allowed_splits`를 갖습니다. `shards`의 각 항목은 manifest 기준 상대 `path`, `source_id`, `language` (`ko`, `ja`, `en`, `es`), `split` (`train`, `dev`, `test`), SHA256 소문자 64자리인 `sha256`, `language_review: "approved"`를 갖습니다.

shard는 UTF-8 JSONL입니다. 한 줄마다 `id`, `family`, `language`, `text`가 들어갑니다. 같은 출처 문서나 파생 대화에서 나온 기록에는 동일한 `family`를 씁니다. 감사에 사용될 원문과 승인 manifest는 학습 실행과 별도 경로에 둡니다.

```bash
python -m dovis_lm audit-corpus /data/corpus/manifest.json \
  --language-reference /data/language-audit/en-es-reference.jsonl
python -m dovis_lm prepare-tokenizer /data/corpus/manifest.json \
  --language-reference /data/language-audit/en-es-reference.jsonl \
  --language ko --output /data/tokenizer-inputs/ko-v1
```

언어 판별 참조는 모델 데이터와 별도로 원어민이 검토한 영어·스페인어 UTF-8 JSONL입니다. 각 줄에는 `language`와 `text`가 필요합니다. 한일 문장은 문자 체계, 영서 문장은 문자 체계와 문장 내부의 겹치는 단어 창에서 문자 trigram을 확인합니다. 혼입 또는 애매한 구간이 발견되면 해당 행·구간을 가리키며 빌드가 중단됩니다. 원어민이 확인한 정제본과 새 manifest를 사용해 다시 검사합니다. 검사 범위 밖의 언어, 짧은 인용, 고유명사는 놓치거나 정당한 자료가 격리될 수 있어 실제 자료 사용 전 표본 감사와 근중복 검사를 수행합니다.

선택한 학습 shard를 다시 해시로 확인하고 `input.txt`와 원본·검사 참조·출력 SHA256을 담은 `receipt.json`을 임시 경로에 완성합니다. 두 파일을 동기화한 뒤 새 결과 디렉터리 이름으로 한 번에 게시합니다. 강제 종료 후에는 숨김 임시 디렉터리가 남을 수 있습니다. 소비자는 명시한 최종 디렉터리와 receipt의 입력 해시를 사용합니다.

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

JSON의 `gpu_memory`에 초기화, 워밍업, 측정, 전체 실행의 최대 allocated·reserved를 각각 남깁니다. 전체 값은 CUDA 장치 설정 직후부터 각 구간의 최댓값이며 PyTorch 할당기 기준입니다. AdamW 상태는 첫 실제 업데이트가 일어난 구간에 잡힙니다.

비유한 손실 또는 어휘 기준 상한 `max(10, 4 × ln(vocabulary))`을 넘는 손실은 역전파 전에 중단합니다. FP32 비유한 gradient norm도 업데이트 전에 중단합니다. FP16에서 업데이트가 건너뛰어지고 GradScaler의 scale이 내려가면 회복 가능한 overflow로 기록합니다. 연속 8회 건너뛰거나, scale 하향 없이 업데이트가 누락되거나, 측정 중 실제 업데이트가 전혀 없으면 실패로 기록합니다. 실패 JSON에는 이유, 구간, 진행 상태와 그때까지의 메모리 피크를 남깁니다. [PyTorch AMP](https://docs.pytorch.org/docs/2.15/amp.html) · [CUDA 메모리 피크](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.reset_peak_memory_stats.html)

처리량은 측정 구간의 모든 처리 토큰과 실제 업데이트에 기여한 토큰을 구분합니다. 손실·업데이트 검사 비용을 포함합니다. 문맥 256·1,024에서도 같은 토큰/스텝을 맞추려면 accumulation을 각각 32·8로 지정하고 별도 출력에 저장합니다.
