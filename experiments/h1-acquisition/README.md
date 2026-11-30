# H1 개발용 대화·외국어 이해 업데이트

확보한 H1 그림 세계 학습자를 실제 PNG와 상대가 생성한 발화에 연결하는 **개발용 절차 검사**입니다. 원래42개 `mutual_lab` 소스, native/acquisition 로더와 개발 체크포인트의 연구 입장 차단을 바꾸지 않습니다. 실제 자연어 코퍼스 모델의 학습과도 별도입니다.

`docs/candidate-freeze.md`는 H1 후보와 향후 보호된 모국어 평가의 입장 정책을 고정합니다. 보호 평가의 점수나 PNG를 열지 않으며, 기존 개발 체크포인트를 연구용 모국어 상태로 재분류하지 않습니다. 보호 평가 게이트 자체의 구현·실행은 이번 단계에 포함하지 않습니다.

`configs/development-smoke.json`은 한국어/일본어 replica0의 고정 최종9600 가중치, 이미지 prior,32회 노출과 네 조건을 명시합니다. 두 생성기가 처음에 만든 발화 스트림을 고정하고, 같은 공유 그림에서 각자의 이해부만 새 Adam으로 업데이트합니다. 학습자는 PNG·실제 상대 발화·세 PNG 대안만 받으며 정답 문장이나 Scene 메타데이터는 받지 않습니다. 공유 그림을 정답 선택지로 하는 대조 학습 신호는 주어집니다. 고정 화자의 발화와 시각 경험을 연관시키는 실험이며 적응적인 되묻기·협상은 측정하지 않습니다.

네 조건은 정상 연결, 업데이트0회, 발화 슬롯 순열로 연결 섞기, H1 이해부 전체를 원래 초기값으로 되돌리기입니다. 섞기 조건은 텍스트와 PNG의 주변 분포를 유지하지만 텍스트 순서와 연결은 바꿉니다. 실제 생성 오류는 점수로 고치거나 걸러내지 않으며, 처리 불가능한 빈 발화 등은 원시 기록을 남기고 실패로 종료합니다. 네 조건 모두 같은 원본에서 시작하며 중간 최고점을 선택하지 않습니다.

평가는 노출0/8/16/32회에 own-language 네 문형, foreign-language 네 문형, 실제 고정 상대 발화를 분리합니다. 평가 문형은 학습에 들어가지 않습니다. 평가 그림은 이번 L2 노출에서 제외한 개발28쌍이지만 L1 개발에 이미 사용됐으므로 새로운 연구용 일반화 자료로 설명하지 않습니다. 사전 이해도는 실제로 측정하고,4지선다 우연 수준.25나 보정 정확도0을 억지로 맞추지 않습니다.

절차 통과 조건은 이해 가중치의 실제 변화, 생성기/시각 경로/고정 특징의 불변, 평가 중 상태 불변, 업데이트0회 대조와 aligned16→32회 저장·재개의 정확한 일치입니다. **외국어 정확도의 향상은 smoke 통과 조건이 아닙니다.** 한 초기화 블록·한 언어쌍의 결과로 언어 거리나 학습 속도 차이를 결론내리지 않습니다.

## 실행

CPU Torch·NumPy·Pillow와 원본 `DoVIS-L1-H1-12-validated-models.zip` 또는 아래의 고정 Actions 산출물 세 개가 필요합니다. 원본 ZIP 경로는 ZIP 전체의 SHA와 내부 두 모델·prior·sidecar·blueprint를 확인합니다. 각 실행은 새 출력 디렉터리에 필요한 파일만 풉니다.

```bash
python run_smoke.py --models-zip /path/to/DoVIS-L1-H1-12-validated-models.zip \
  --output /path/to/new-run --revision PREPARATION_COMMIT_40_HEX
```

실제 실행 전 계획과 구현을 GitHub에 고정하고 준비 커밋을 전달합니다. 보고서에는 계획·스트림·소스·원본 파일 해시, 네 조건의 학습 곡선, 원시 평가 행, 생성 오류, 모든 상태 검사를 남깁니다. 상태는 별도 `h1-development-acquisition-v1`/`h1-development-pair-acquisition-v1` 형식이며 기존 연구 로더가 읽는 native/acquisition 형식으로 저장하지 않습니다.

새 스냅샷의 복원 전에는 같은 허용 PNG 풀을 `warm()`해 각 캐시 텐서를 독립적으로 재구성해야 합니다. Adam 상태·순서·카운터·개인 RNG와 캐시를 검증해 복원합니다. 정확한 재개는 이번 CPU 수치 환경에서 확인하며, 다른 환경의 정규 특징 값이 비트 단위로 다르면 복원을 거부합니다. 쌍 체크포인트는 두 학습자를 한 tensor 파일에 담고, 해당 SHA의 sidecar가 게시된 경우에만 유효합니다. 새 저장의 실패로 이전 파일을 덮어쓰지 않습니다.

```bash
python -m unittest discover -s tests -v
```

CI는 작은 합성 H1 체크포인트 fixture의 업데이트·동결·평가·저장/재개와 데이터/계획 경계를 검사합니다. 원본32회 예비 실험이나 보호 평가를 매 CI마다 다시 실행하지 않습니다.

### Reboot에서 H1 CUDA 검증

[Reboot PyTorch 설치 안내](../neural-device/README.md)에 따라 별도 환경을 준비한 뒤, 저장소의 `experiments/h1-acquisition`에서 실행합니다. CUDA 모드는 GPU 배정 한 개를 사용합니다. PNG 해석과 고정 CNN은 CPU에서 실행하고, 시각 특징을 CUDA로 보내 기존 이해·생성 GRU를 실행합니다. deterministic FP32와 원래 자료·시드·네 조건을 사용합니다. 같은 CUDA 환경의 연속 실행과 복원을 비교하며 CPU와 CUDA의 결과가 비트 단위로 일치한다고 가정하지 않습니다.

```bash
gpu-run --gpus 1 --time 00:15:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 DOVIS_TEST_H1_CUDA=1 \
  python -m unittest discover -s tests -v

REVISION="$(git rev-parse HEAD)"
gpu-run --gpus 1 --time 01:00:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python run_smoke.py --device cuda --allocated-gpu \
  --models-zip /path/to/DoVIS-L1-H1-12-validated-models.zip \
  --revision "$REVISION" --output /path/to/durable-results/h1-cuda-smoke
```

L2 역전파 중에는 이해부만 학습 모드로 두고, 생성기와 시각 경로의 평가 모드 및 동결 상태를 유지합니다. 업데이트가 성공하거나 실패하면 이해부의 기존 모드를 복원합니다. 고정 H1 이해 GRU의 dropout은 0입니다.

`summary.json`에 CUDA 장치와 실행 환경, 네 조건의 결과, aligned 16→32회 재개의 상태 일치 여부를 기록합니다.

### 원본 전달 ZIP 없이 Actions 산출물로 실행

[원래 H1 학습 실행](https://github.com/doheyn1008/DoVIS/actions/runs/43674421396)의 attempt 1에서 생성한 아래 **원본 Actions ZIP 세 개**를 같은 디렉터리에 지정된 이름으로 저장합니다. GitHub 로그인 후 산출물 링크에서 내려받거나 GitHub CLI의 `gh api repos/doheyn1008/DoVIS/actions/artifacts/ID/zip` 출력을 파일에 저장합니다.

| GitHub Actions 산출물 | 로컬 파일 이름 |
| --- | --- |
| [한국어 replica 0](https://github.com/doheyn1008/DoVIS/actions/runs/43674421396/artifacts/14146575902) | `dovis-h1-actions-ko-r0.zip` |
| [일본어 replica 0](https://github.com/doheyn1008/DoVIS/actions/runs/43674421396/artifacts/14145613312) | `dovis-h1-actions-ja-r0.zip` |
| [공통 prior와 run context](https://github.com/doheyn1008/DoVIS/actions/runs/43674421396/artifacts/14146095617) | `dovis-h1-actions-input.zip` |

검증기는 각 Actions ZIP 전체의 SHA256, 고정 계획의 SHA256, 두 final-9600 가중치·사이드카·각 설정 파일과 공통 prior·사이드카의 SHA256을 모두 확인합니다. 학습 커밋, 실행 번호·attempt, H1 factory와 첫 초기화 블록도 확인합니다. 입력 파일을 다시 압축하지 않고 다운로드한 ZIP 바이트를 그대로 사용합니다. GPU 없이 검증한 뒤 같은 디렉터리를 smoke에 전달할 수 있습니다.

```bash
ACTIONS="$HOME/dovis-inputs/h1-actions"
python h1_actions_inputs.py --artifacts "$ACTIONS"

REVISION="$(git rev-parse HEAD)"
gpu-run --gpus 1 --time 01:00:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python run_smoke.py --device cuda --allocated-gpu \
  --actions-artifacts "$ACTIONS" --revision "$REVISION" \
  --output /path/to/durable-results/h1-cuda-smoke-actions
```

실행 결과의 `input-provenance.json`에 어떤 Actions ZIP과 멤버를 검증했는지 기록합니다. 두 모델과 공통 prior의 바이트, 네 조건, 시드, 평가 지점과 재개 기준은 그대로입니다. 테스트와 smoke는 모두 통과한 뒤에 v2 본학습을 시작합니다.

## 후속: 점수 없는 모국어 평가 입장 검사

`native_preflight.py`는 기존 native 분할의 색·도형·관계와 native 내부에서만 만들 수 있는 이진 진단 수를 검사합니다. 기존 분할은 다섯 색 범위와 색/도형/결합 진단을 충족하지 않아 `indeterminate_coverage`입니다. PNG·점수·체크포인트를 열거나 모국어 자격을 부여하지 않습니다.

별도 v2 준비 계획은 기존 개발83쌍만 학습40/개발15/새 native28쌍으로 재분할하고 새12개 L1 초기값을 고정합니다. 새 native28쌍도 과거 후보 개발에 포함됐다는 이력을 보고서에 표시합니다. 새 가중치의 분할 검증용이며 역사적으로 손대지 않은 의미 평가 집합으로 설명하지 않습니다. 기존 prior는 새 native와 겹치므로 재사용하지 않습니다.

```bash
python native_preflight.py --output /path/to/new-preparation \
  --check-against results/2026-11-28-native-preparation
```

표준 라이브러리만 필요하며 기존 결과 디렉터리를 덮어쓰지 않습니다. [진행 결과와 범위](results/2026-11-28-native-preparation/README.md), [v2 준비 계획](configs/native-v2-preparation.json)을 참고하세요. 이 단계는 새 학습 실행기나 정식 L2 연구를 실행하는 요청이 아닙니다.

### v2 새 모국어 가중치 학습

`native_v2.py`를 실행하는 별도 v2 검증입니다. 준비 manifest를 재현하고 train 40쌍, dev 15쌍, native 28쌍을 검증합니다. 기존 22개 보호쌍은 예약 상태로 두며 dev는 학습에 사용하지 않습니다. 새 공통 이미지 prior는 seed 129001로 train PNG 160장에만 맞춥니다. H1의 기존 B1·mixed_blocks·독립 분기 clipping 규칙으로 ko/ja/en/es × 기존 v2 초기화 세 블록을 각각 새로 시작하고 9,600스텝을 수행합니다.

지속 저장소의 새 절대 경로를 지정합니다. 먼저 계획과 공유 prior를 한 번씩 생성합니다.

```bash
ROOT=/path/to/durable-results/h1-native-v2
python native_v2.py plan --output "$ROOT"
python native_v2.py prior --output "$ROOT"
```

아래 명령은 GPU 한 개에 셀 하나를 배정합니다. 분리된 터미널에서 언어와 replica를 달리해 실행하면 클러스터가 독립 할당한 GPU를 병렬로 쓸 수 있습니다. 모든 언어에 replica 0, 1, 2를 한 번씩 배정합니다. 같은 셀에 두 작업을 넣으면 잠금에서 한 쪽이 실패합니다. 동시 GPU 수는 Reboot가 허용해 실제로 배정한 수를 따릅니다.

```bash
gpu-run --gpus 1 --time 01:00:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python native_v2.py train --device cuda --allocated-gpu --output "$ROOT" \
  --language ko --replica 0 --seconds 3300
```

한 번에 두 작업을 배정받을 수 있다면 같은 `ROOT`를 설정한 두 터미널에서 아래 함수와 각 작업 목록을 실행합니다. 각 목록은 순차 실행하며 작업이 실패하거나 시간 제한에 닿으면 그 목록만 멈춥니다.

```bash
run_cells() {
  local cell
  for cell in "$@"; do
    gpu-run --gpus 1 --time 01:00:00 \
      env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      python native_v2.py train --device cuda --allocated-gpu --output "$ROOT" \
      --language "${cell%-*}" --replica "${cell##*-}" --seconds 3300 || return
  done
}

# 첫 터미널
run_cells ko-0 ja-0 en-0 es-0 ko-1 ja-1

# 둘째 터미널
run_cells en-1 es-1 ko-2 ja-2 en-2 es-2
```

`cells/ko-r0/` 아래에서 `latest.json`이 SHA256을 검증할 마지막 체크포인트를 가리킵니다. 200스텝마다 모델·Adam·CPU/CUDA 및 표집 RNG·스트림 해시를 게시합니다. `attempt-*.json`은 시도 상태, `training.json`은 게시한 구간의 동기화된 wall time·처리량·GPU peak allocated/reserved 메모리를 기록합니다. 처리량에는 표집·PNG 특징 처리·스트림 해시가 포함됩니다. 체크포인트 저장과 평가는 측정 구간에서 제외합니다. 3,300초는 할당 종료에 앞서 저장할 시간을 남기는 구간 기본값입니다.

시간 제한 또는 종료 뒤에는 같은 환경·출력 경로·언어·replica로 기존 명령에 `--resume`을 붙입니다. 마지막으로 게시된 업데이트부터 이어가며 완료한 9,600스텝 체크포인트에서 추가 학습을 수행하지 않습니다. 갑작스러운 종료로 `running`만 남아도 잠금이 풀린 뒤 마지막 정상 포인터부터 이어갑니다. prior 단계에는 중간 저장이 없으므로 실패 결과를 보존하고 모델 학습 시작 전에 원인을 확인합니다.

동일한 실행 환경에서 12개 최종 체크포인트가 모두 확인된 뒤에만 v2 native를 엽니다.

```bash
gpu-run --gpus 1 --time 01:00:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python native_v2.py evaluate --device cuda --allocated-gpu --output "$ROOT"
```

`evaluation/`에 각 문항의 예측·생성 trace·이진 진단과 12개 결과의 요약을 남깁니다. 최종 체크포인트의 이해·유효 생성·역할·색·도형·결합 여섯 원시 점수 각각 90%와 native 내부 최소 8 anchor·2쌍을 적용합니다. 새 native 28쌍의 과거 후보 개발 이력을 보고하며 결과는 v2 개발 검증으로 기록합니다.
