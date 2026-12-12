# 1,000만 파라미터 한국어 코퍼스 파일럿

10,130,688개 파라미터의 무작위 초기화 모델에서 실제 한국어 텍스트 입력, 학습 손실, 보류한 개발 문서의 손실과 결과 저장을 점검합니다. 첫 파일럿은 한국어 한 언어입니다. 위키백과 문단은 설명문 중심이므로 대화 능력은 별도의 원어민 작성 다중 턴 개발 자료로 평가합니다.

## 후보 자료와 검토

`wiki-sources.json`은 한국어 위키백과 문서 26개의 page ID, 정확한 리비전 ID와 train/dev 배치를 기록합니다. `collect_kowiki.py`는 리비전 HTML에서 산문 문단을 추출하고 문자 기반 선별과 정확 중복 제거를 적용합니다. 결과에는 데이터 SHA256, 문서별 원문·저자 이력 링크, 라이선스와 추출 방식이 들어갑니다. 자료를 이동할 때 `attribution.json`과 `selection.json`을 함께 보관합니다. [MediaWiki 고정 리비전 API](https://www.mediawiki.org/wiki/API:REST_API/Reference) · [Wikimedia 재사용 조건](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)

첫 실행에서 학습 20개 문서 계열의 340개 문단과 개발 6개 문서 계열의 57개 문단을 확보했습니다. 문자 검사로 156개 문단을 제외했습니다. train/dev 사이에 이 파일럿의 5단어 단위 근중복 기준을 넘는 문단은 없었습니다. `language-screen-reference.jsonl`은 기존 검증기 실행에 필요한 별도 영어·스페인어 참조이며 한국어 토크나이저 학습 파일에서 제외됩니다. 현재 참조는 한국어 문자 검사 개발용입니다.

수집본은 `candidate-manifest.json`에서 권리와 언어 검토를 `pending`으로 기록합니다. 승인본에는 재사용 조건과 예외, 한국어 본문·외국어 인용 여부를 확인한 문단만 남깁니다. 제거한 문단이 있으면 새 shard의 SHA256을 기록하고 `approved-manifest.json`으로 별도로 게시합니다. manifest와 shard에 승인 표기가 있어도 준비 단계에서 본문·해시·근중복을 다시 검사합니다.

## 입력 준비

저장소를 체크아웃하고 아래 명령을 실행합니다. 대화 데이터와 H1/v2 산출물은 파일럿 입력에서 제외합니다.

```bash
repo="$PWD"
track="$repo/experiments/monolingual-transformer"
pilot="$track/pilot"
python_bin="$repo/experiments/mutual-understanding/.venv-neural/bin/python"
output_root="$HOME/dovis-results/monolingual-transformer-pilot"
mkdir -p "$output_root"
run_root="$(mktemp -d "$output_root/ko.XXXXXXXX")"
"$python_bin" -m pip install --target "$run_root/deps" 'sentencepiece==0.2.3'
export PYTHONPATH="$track/src:$repo/experiments/neural-device:$run_root/deps"

"$python_bin" "$pilot/collect_kowiki.py" --lock "$pilot/wiki-sources.json" \
  --language-reference "$pilot/language-screen-reference.jsonl" \
  --output "$run_root/candidate-ko"
```

검토된 manifest가 게시된 뒤 입력을 준비합니다. 학습 텍스트에서만 8,192개 어휘의 byte-fallback SentencePiece BPE를 fit하고, 개발 문단은 고정한 토크나이저로 변환합니다. 토크나이저·데이터·분할의 SHA256과 각 토큰 수는 `pilot-receipt.json`에 기록합니다.

```bash
"$python_bin" "$pilot/prepare_pilot.py" \
  --manifest "$run_root/candidate-ko/approved-manifest.json" \
  --language-reference "$pilot/language-screen-reference.jsonl" \
  --output "$run_root/prepared"
```

## 나중에 파일럿만 실행하는 명령

입력 receipt의 `max_steps` 이내에서 첫 실측을 합니다. 초기 권장치는 8스텝입니다. FP32, seed 17, context 256, micro-batch 1, accumulation 4를 고정합니다. 이 실행기는 최대 256스텝과 중복 없는 학습 블록 한 회만 허용합니다. 개발 손실은 같은 블록에서 0스텝과 32스텝 간격 및 마지막 스텝에 계산합니다. 실행 보고서에는 처리량, 학습·개발 손실, 체크포인트 SHA256과 중단 원인이 들어갑니다.

```bash
steps="$("$python_bin" -c 'import json,sys; print(min(8,json.load(open(sys.argv[1]))["max_steps"]))' \
  "$run_root/prepared/pilot-receipt.json")"
gpu-run --gpus 1 --time 00:15:00 \
  env PYTHONPATH="$PYTHONPATH" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  "$python_bin" "$pilot/run_pilot.py" --prepared "$run_root/prepared" \
  --output "$run_root/pilot-8" --steps "$steps" --device cuda --allocated-gpu
```

완료 체크포인트는 개발 결과 보존용입니다. 이 짧은 실행의 중간 재개는 지원하지 않습니다. 다음 규모를 판단할 때는 보류한 개발 문서의 손실, 바이트당 토큰 수, 출처별 제외율을 함께 봅니다. 대화 능력 검증과 장시간 학습은 별도 작업입니다.

## 검수 완료된 8스텝 입력

[한국어 코퍼스 검수 기록](reviews/ko-wikipedia-review.md)에 채택 문단의 출처와 SHA256, 토크나이저와 train/dev 입력 수를 기록했습니다.

## 확대 코퍼스 학습량 비교

`collect_expansion.py`는 작업 #68의 문서 계열을 제외하고 생활·교통·문화·자연의 한국어 위키백과 리비전을 고정합니다. `publish_expansion.py`는 공개 출처 및 본문 검사와 실제 표본 검수 기록의 해시를 확인한 후 학습·개발을 문서 계열 단위로 만듭니다. 작업 #68 토크나이저는 자료 분량을 가늠하는 데만 쓰고, 새 모델은 `prepare_pilot.py`가 확대 학습 분할에 맞춰 fit한 새 토크나이저를 사용합니다. [MediaWiki 요청 지침](https://www.mediawiki.org/wiki/API:Etiquette)

`comparison_schedule.py`는 분할별 토큰을 문서 계열에서 다시 재현하고, 학습용 512개 블록의 순서와 주제마다 16개씩 총 64개 개발 블록을 고정합니다. `run_pilot.py --steps 128 --schedule /path/to/schedule.json --schedule-sha256 APPROVED_SHA256`은 seed 17, FP32, context 256, accumulation 4로 한 번 실행하고 같은 개발 패널을 0·8·32·64·128스텝에서 평가합니다. 승인 시 기록한 일정 SHA256을 별도로 전달합니다.

작업 #71 원본이 있으면 CPU에서 다음과 같이 토큰·일정·보고서의 일치를 확인할 수 있습니다. 새 일정이 원본과 바이트 단위로 동일한지 검사합니다. 별도 `--checkpoint`를 주면 가중치 파일도 역직렬화 없이 해시로 확인합니다.

```bash
PYTHONPATH=src python pilot/verify_job71.py \
  --archive /path/to/reviewed-128-inputs.zip --report /path/to/report.json
```
