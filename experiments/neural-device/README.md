# Reboot에서 기존 neural GRU 실행하기

`mutual_lab`의 **처음부터 학습하는 GRU**에 단일 장치 실행을 추가한다. 다국어 사전학습 모델·외부 API·모델 서버를 사용하지 않는다. 기존 CPU CLI도 계속 사용할 수 있다. H1 개발 모델(`producer_context` 등)과 `endpoint-batch`는 이 어댑터의 대상이 아니다.

기존42개 코어 소스와 해시 목록은 그대로 둔다. 원래 함수의 코드를 별도 의존성 사전에 바인딩해 L1 학습 루프·L2 리플레이·동시 발화 순서·대조 조건·스크리닝·이해도 계산·중단/재개를 재사용한다. 원래 모듈의 전역 변수는 수정하지 않는다. 변경 범위는 모델 초기화 시 장치 처리, 텐서·픽셀 특성 이동, CPU 체크포인트 직렬화와 실행 기록이다.

## 환경과 검증 범위

사용자 제공 Reboot 환경: Ubuntu Server26.04.1, RTX2080Ti11GB×2(SM7.5), i7-13700KF, RAM64GB, 드라이버595.99.02, 기본 Python3.14.4, uv0.13.8. SSH·배정/반환·clone·CPU demo 저장은 사용자가 확인했다. RTX 2080 Ti 단일 GPU의 실제 벤치마크와 CUDA 통합 테스트 결과는 [PR #12의 Reboot 검증 기록](https://github.com/doheyn1008/DoVIS/pull/12)에 있습니다.

`nvidia-smi`의 CUDA13.2는 드라이버가 지원하는 CUDA 상한이며 설치된 toolkit이나 PyTorch 빌드를 뜻하지 않는다. PyTorch 공식 릴리스 표에2.15의 Python3.14 및 CUDA13.2/Turing7.5가 포함돼 있다. 이는 설치 후보의 근거이며 이 서버의 검증 결과는 아니다. `doctor`가 실제 torch/CUDA/cuDNN/빌드 아키텍처와 할당 GPU의 GRU forward/backward를 확인한다.

- [PyTorch 릴리스·CUDA 지원 표](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#release-compatibility-matrix)
- [설치 선택기](https://pytorch.org/get-started/locally/)
- [NVIDIA 드라이버·아키텍처 표](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)
- [PyTorch 재현성 안내](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## 설치: GPU 연산 없음

서버 저장소를 이 PR 브랜치로 전환한 뒤 실행한다. 기존 demo 환경을 보존하는 별도 venv다. sudo·Docker·Slurm 설치·toolkit 설치를 요구하지 않는다.

```bash
cd /data/users/doheyn/DoVIS/experiments/mutual-understanding
uv venv --python 3.14 .venv-neural
source .venv-neural/bin/activate
command -v python
uv pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cu132
uv pip install 'numpy==2.5.4' 'Pillow==12.3.0'
cd ../neural-device
mkdir -p runs checkpoints
uv pip freeze > runs/installed-packages.txt
python -m device_lab --help
```

일치하는 wheel이 없으면 설치 선택기에서 Linux/Pip/Python과 **SM7.5를 포함하는 CUDA 빌드**를 확인하고 버전·인덱스를 함께 기록한다. 필요한 빌드에 Python3.14 wheel이 없을 때만 별도 `uv venv --python 3.12 ...`를 만든다. 무조건 최신 CUDA 빌드로 올리지 않는다. TITAN V/Xp에는 이 설치 예시를 적용하지 않는다.

GPU 없는 개발 환경은 별도 venv에 `torch==2.15.0+cpu`를 `https://download.pytorch.org/whl/cpu`에서 설치하고 같은 numpy/Pillow를 설치한다. 모든 명령의 기본 장치는 `cpu`다. CUDA 요청 실패 시 CPU로 자동 전환하지 않는다.

## 배정 규칙과 가장 작은 확인

**모든 GPU 연산은 `gpu-run`, `gpu-shell`, `gpu-submit` 안에서만 실행한다.** CUDA doctor도 GPU 연산이다. 아래는 일반 SSH 셸에서 배정을 요청하는 명령이다.

```bash
gpu-run --gpus 1 --time 00:05:00 \
  python -m device_lab doctor --device cuda --allocated-gpu --output runs/reboot-doctor.json
```

`--allocated-gpu`는 배정 안에서 실행한다는 확인이며 배정을 생성하거나 증명하지 않는다. 코드가 wrapper의 `CUDA_VISIBLE_DEVICES`를 요구하고 그대로 기록한다. 이 변수를 직접 설정·덮어쓰지 않는다. `cuda:0`은 **배정 안에서 보이는 첫 GPU**다. 한 프로세스는 한 장치만 사용하며 두 GPU의 메모리를 합치지 않는다. `cuda:1`은 실제 배정에 두 번째 장치가 보일 때만 사용할 수 있다.

일반 배정 최대6시간, 학술 연구 예약 최대14일이다. 예약은 승인·활성 상태를 확인한다. 개인 데이터는100GB 이하를 권고하며 `du -sh runs checkpoints`로 점검한다. SSH 자동 반복 접속을 만들지 않는다.

## 작은 smoke: 연구 결과로 사용하지 않음

`configs/smoke.json`은 L1 업데이트2회, 대화2회의 별도 연결 확인용 설정이다. 연구 설정을 덮어쓰지 않는다. 짧게 학습한 모델은 native 적격성 검사에서 탈락할 수 있으며 이를 우회하지 않는다.

```bash
gpu-shell --gpus 1 --time 00:15:00
# 배정 셸 안에서 같은 venv와 experiments/neural-device 경로 확인:
python -m device_lab train-native configs/smoke.json --language ko \
  --device cuda --allocated-gpu --output checkpoints/smoke-ko.pt
python -m device_lab train-native configs/smoke.json --language ja \
  --device cuda --allocated-gpu --output checkpoints/smoke-ja.pt
python -m device_lab run configs/smoke.json --device cuda --allocated-gpu --output runs/smoke
exit
```

GPU 없는 환경은 세 Python 명령에서 `--device cpu`를 쓰고 `--allocated-gpu`를 뺀다. 서버 CPU 배정이 필요하면 `gpu-run --gpus 0 --time 00:15:00 ...` 안에서 실행한다.

연구 실행은 기존 연구 JSON·원래 native 체크포인트를 그대로 지정한다. 프로파일·데이터 분할·seed·업데이트 수·배치·리플레이·평가 횟수는 자동 변경하지 않는다. float32와 기존 CPU 스레드1개를 유지하며 AMP/TF32/`torch.compile`을 켜지 않는다. CUDA deterministic 알고리즘과 cuDNN 설정을 기록한다. `CUBLAS_WORKSPACE_CONFIG`는 CUDA 초기화 전에 설정하며 미지원 deterministic 연산은 오류로 종료한다.

## 체크포인트와 재개

기존 `mutual-gru-v1` 형식과 SHA256 sidecar, native/acquisition 구분, monolingual 이력·프로파일·분할 검증을 재사용한다. 가중치·Adam 상태를 CPU 텐서로 저장해 기존 CPU 로더도 읽을 수 있다. 로딩은 CPU에서 시작하고 모델을 선택 장치로 이동한 뒤 optimizer를 복원한다. Adam 모멘트는 파라미터 장치에 맞춰지고 비-capturable Adam의 step 카운터는 PyTorch의 CPU 규칙을 따른다. H1 개발 체크포인트를 native 적격 모델로 바꾸지 않는다.

대화 중 중단되면 정상적으로 저장된 `learning_checkpoint.json`이 가리키는 **마지막으로 완료된 평가 시점**부터 재개한다. 쓰다 만 체크포인트는 선택되지 않는다. 기존에 없는 L1 `train-native`의 중간 재개는 추가하지 않는다. L1 장시간 작업은 먼저 benchmark로 시간을 추정한다.

시간 제한·SIGKILL로 `events.jsonl`의 마지막 JSON 레코드가 잘리면 기존 코어의 재개 파서가 오류를 낸다. 이 경우 자동 복구를 보장하지 않는다. 원본 실행 폴더를 보존하고 **별도 사본**에서 마지막 레코드만 불완전한지 확인한다. 완전한 앞선 레코드들은 그대로 두고 불완전한 끝부분만 제거한 사본을 `RUN_DIR`로 지정한다. 중간 레코드나 체크포인트/sidecar가 손상됐다면 이 절차로 재개하지 않는다.

```bash
# RUN_DIR을 실제 실행 폴더로 바꾸고 새 배정 요청:
gpu-run --gpus 1 --time 00:15:00 \
  python -m device_lab resume RUN_DIR --device cuda --allocated-gpu --output runs/resumed
```

재개는 새 결과 폴더에 저장한다. 과거 CPU 결과도 재개 가능하다. CPU↔CUDA 또는 다른 논리 장치로 바꾸려면 `--allow-device-change`가 필요하고 기록에 남는다. 장치·라이브러리 변경 전후를 동일한 수치 실행으로 취급하지 않는다. 같은 seed라도 장치/버전/플랫폼 간 완전한 재현성은 보장하지 않는다. 기존 Python 리플레이 RNG를 보존한다. 현재 모델은 dropout·확률 디코딩·학습 중 torch 난수를 쓰지 않으며 초기화는 같은 seed로 CPU에서 수행한다.

## 같은 설정으로 CPU/GPU 측정

```bash
gpu-run --gpus 0 --time 00:10:00 \
  python -m device_lab benchmark configs/smoke.json --device cpu \
  --warmup 2 --steps 10 --output runs/benchmark-cpu.json
gpu-run --gpus 1 --time 00:10:00 \
  python -m device_lab benchmark configs/smoke.json --device cuda --allocated-gpu \
  --warmup 2 --steps 10 --output runs/benchmark-cuda.json
```

이후 **동일한 실제 연구 JSON**으로 반복 측정한다. benchmark는 train 분할만 사용하고 일회용 모델을 버리며 연구 평가를 하지 않는다. 워밍업 후 동기화한 wall time, steps/s, examples/s, 선택 장치에서 이 프로세스의 최대 allocated/reserved 메모리, CPU 시간, 모델 크기, 설정·seed·워크로드 해시를 기록한다. Python과 측정 중 픽셀 캐시 미스가 포함되며 순수 커널 시간은 아니다. cold start/warmup은 제외한다. 작은 GRU는 GPU 전송·디코딩 비용 때문에 더 느릴 수도 있다. 실제 측정 없이 속도 향상을 주장하지 않는다.

벤치마크 측정에는 Adam 업데이트 전 gradient norm의 유한성 검사도 포함한다. loss가 유한해도 gradient norm이 NaN/Inf이면 가중치를 업데이트하지 않고 실패로 기록하며 처리량을 성공 결과로 내보내지 않는다.

워밍업을 시작하면 기존 출력 보고서를 `running`/`phase: warmup`으로 교체한다. 워밍업 오류는 `failed`, Ctrl+C는 `cancelled`로 기록하고 이전 성공 결과의 처리량을 남기지 않는다. 워밍업과 실패 보고서 저장은 학습 시간 측정에서 제외한다.

L1 옆의 `*.performance.json`과 실행 폴더의 `performance.json`은 전체 실행 구간 측정이다. `device_execution.json` 및 체크포인트의 `device_execution`에는 버전·장치·정밀도·코드 커밋·소스 해시가 들어간다. 기존 summary/CSV 필드는 보존한다. SIGKILL 등으로 남은 `starting`/`running` 기록은 성공을 뜻하지 않는다. `summary.json`과 마지막 재개 체크포인트를 함께 확인한다.

긴 배치는 작업 경로와 venv Python의 절대 경로를 명시한 스크립트로 `gpu-submit --gpus 1 --time 02:00:00 --output runs/train-%j.log train.sh`에 제출한다. 로그 디렉터리는 미리 만들고 대기 중 코드·venv를 이동하지 않는다. 배정 셸은 `exit`로 반환한다.

## 검증

```bash
python -m unittest discover -s tests -v
# 실제 GPU 테스트는 배정 안에서만 명시적으로 선택:
gpu-run --gpus 1 --time 00:15:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 DOVIS_TEST_CUDA=1 \
  python -m unittest discover -s tests -v
```

GPU 테스트는 CPU fixture와 프로세스를 공유하므로 위 명령처럼 Python 시작 전에 `CUBLAS_WORKSPACE_CONFIG`를 설정합니다. 테스트 모듈도 CUDA opt-in 실행에 한해 unset 값을 `:4096:8`로 초기화하며 기존 설정을 덮어쓰지 않습니다.

기본 테스트는 배정 검사 순서·동기화·실패 기록·42개 고정 소스를 확인한다. 실제 torch CPU 테스트는 원래 코드와 가중치/상태/평가 동일성, optimizer 체크포인트, 중단·재개와 원래 모듈 비변경을 확인한다. GPU 테스트는 GPU L1 업데이트, CPU→GPU→CPU 체크포인트/Adam 복원과 GPU benchmark를 실행한다. CPU CI 통과는 GPU 호환성 통과가 아니다.
