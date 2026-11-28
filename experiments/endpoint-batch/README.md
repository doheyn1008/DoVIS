# 외부 API / 로컬 모델 공통 실험 클라이언트

[배치·중단·재개 사용법](docs/batch.md)

다음 실행 단계: [서버 정보 대기 중인 한·일1회 파일럿](docs/first-gpu-pilot.md)

Python3.11+ 표준 라이브러리만 사용하는 CLI다. `mutual_lab`의 기존 그림 입력·언어별 프롬프트·정답 파서·이해도 계산을 재사용한다. 과거 실험의 고정42개 소스는 변경하지 않는다. 새 클라이언트와 원래 endpoint 실행기의 결과·요청 흐름을 GPU 없는 HTTP fixture로 대조한다.

```bash
cd experiments/endpoint-batch
python -m endpoint_batch validate configs/mock.json
python -m endpoint_batch smoke configs/mock.json
python -m endpoint_batch run configs/mock.json
python -m unittest discover -s tests -v
```

mock은 연결 장치 검사용 가짜 출력이며 언어 능력 결과가 아니다. 실제 서버는 `configs/endpoint.example.json`과 `.env.example`을 복사해 설정한다. `.env`는 자동 로딩하거나 실행하지 않으며 `--env-file .env`로 명시한다. 외부 환경변수가 파일보다 우선한다. `${VAR}`는 설정 값에만 치환되며 `api_key_env`에는 키 값이 아닌 환경변수 이름을 적는다. 인증이 없는 로컬 서버는 해당 endpoint의 `api_key_env`를 빈 문자열로 둔다.

```bash
python -m endpoint_batch validate configs/endpoint.example.json --env-file .env
python -m endpoint_batch smoke configs/endpoint.example.json --env-file .env
```

모델 서버 시작은 별도 작업이다. 클라이언트는 `/v1/chat/completions`의 텍스트+PNG image_url 입력을 사용하며 특정 추론 엔진을 시작하거나 모델을 다운로드하지 않는다. SSH 터널의 localhost 주소도 설정할 수 있다. 원격 주소에 직접 연결하려면 기존 실험 정책과 같이 `experiment.allow_remote=true`를 명시한다. redirect 및 암묵적인 프록시 전달은 사용하지 않는다.

`routes.A/B.dialogue`와 `routes.A/B.evaluation`을 각각 endpoint ID로 지정한다. 기본은 같은 학습자 모델에 원래 평가 프롬프트를 전달한다. 외부 평가자를 지정하면 수식·문항은 유지되지만 평가 대상 모델이 달라지므로 `external_evaluator_proxy`로 표시하며 대화 모델 자신의 이해도와 혼동하지 않는다. 평가용 기억은 원래처럼 읽기 전용이다.

각 실행은 기존 `summary.json`, `evaluations.json`, `metrics.csv`, `events.jsonl`, `frozen_captions.json`, `prompts.json`, 그림 assets를 유지하고 `runtime.json`을 추가한다. 요청마다 endpoint/역할·요청 모델·서버 응답 모델·fingerprint·선언 revision·생성 설정·오류·시간을 기록한다. 서버가 제공하지 않는 모델 버전은 null이고, 선언 revision은 독립 검증된 가중치 버전이 아니다. `seed_supported=true`일 때만 seed를 보내며, 기록된 seed로 완전한 재현성을 보장하지 않는다.

실제 GPU·모델 연결은 아직 검증하지 않았다. RTX2080Ti 11GB×2 / TITAN V 12GB×4 / TITAN Xp 12GB×4의 메모리를 합산하지 않으며, 모델 적재 가능성·정밀도·처리량·실행 시간을 보장하지 않는다.

## 공용 GPU에서 실행하기

클라이언트와 모델 서버는 별도 프로세스이며 서로 다른 머신에서 실행해도 된다. 클라이언트에는 Python3.11+ 외의 pip 패키지, GPU, Docker, Slurm, sudo, 웹 UI가 필요하지 않다. 배치 실행과 `doctor`에는 POSIX flock·원자적 rename·fsync가 필요하다. 다른 운영체제나 잠금을 지원하지 않는 파일시스템에서 병렬 배치를 안전하다고 가정하지 않는다.

| 확인된 자원 목록 | 장치당 VRAM | 실측 상태 |
|---|---:|---|
| RTX2080Ti ×2 | 11GB | 미검증 |
| TITAN V ×4 | 12GB | 미검증 |
| TITAN Xp ×4 | 12GB | 미검증 |

모델은 우선 **할당받은 단일 GPU의 사용 가능한 메모리** 범위에서 검토한다. 다른 사용자 점유량, 모델·이미지 처리기·문맥 길이·정밀도·추론 소프트웨어에 따라 적재 여부가 달라진다. 장치 수로 VRAM을 합산하거나 이 목록만으로 같은 dtype/추론 엔진을 모두 지원한다고 판단하지 않는다. 다중 GPU 분산 추론·학습·파인튜닝은 이 클라이언트가 구성하지 않는다.

### 1. 모델 서버 준비 — 서버 담당자

운영진이 정한 추론 도구와 모델로 서버를 시작한다. 이 저장소는 특정 서버 도구의 설치·실행을 자동화하지 않는다. 서버가 받아야 할 인터페이스는 다음과 같다.

- POST `<base_url>/chat/completions`, `model`, `messages`, `temperature`, `max_tokens`, `stream=false`.
- 각 user content의 text와 `image_url`의 PNG data URL. 현재 실험에는 이미지 입력이 필요하다.
- 응답 `choices[0].message.content`의 문자열 또는 text 배열. `model`, `system_fingerprint`, `usage`, `id`는 제공된 경우만 기록한다.
- `seed`는 지원을 확인하고 `seed_supported=true`로 설정했을 때만 보낸다. 미지원 seed를 임의로 재전송하지 않는다.
- 요청 간 숨겨진 대화 상태·도구 실행 없이, 클라이언트가 보낸 문맥으로만 응답하도록 운영한다.

포트는 서버의 loopback에만 열어 SSH로 전달할 수 있다. 외부 공개 포트가 필수 조건이 아니다. 기본 A/B 역할은 **같은 서버·같은 모델**을 공유할 수 있으므로 두 모델의 동시 적재를 전제하지 않는다. 서로 다른 모델을 쓰려면 각각의 적재·동시 점유 가능성을 담당자가 확인한다.

### 2. 실험 클라이언트 준비 — 실행 담당자

먼저 모델 없이 명령과 저장 경로를 확인한다. 아래는 저장소 루트에서 시작한다.

```bash
cd experiments/endpoint-batch
python3 --version
python3 -m endpoint_batch doctor --directory runs/filesystem-check
python3 -m endpoint_batch smoke configs/mock.json --output runs/mock-smoke
python3 -m endpoint_batch plan configs/batch.mock.json
python3 -m endpoint_batch batch configs/batch.mock.json --directory runs/mock-batch --limit 1
# 위 명령은 일부 작업이 남아서 종료 코드2를 반환한다.
python3 -m endpoint_batch batch configs/batch.mock.json --directory runs/mock-batch
python3 -m endpoint_batch status --directory runs/mock-batch
```

`doctor`는 대상 결과 파일시스템에서 원자적 쓰기와 **같은 호스트의 별도 프로세스** 간 잠금/해제를 확인한다. GPU, CUDA, 모델 서버나 다른 호스트의 공유 파일시스템을 검증하는 명령이 아니다. 실제 장치/서버 성능은 별도로 확인한다.

서버가 준비되면 다른 터미널에서 SSH 터널을 유지한다. 아래 사용자·호스트·서버 포트는 실제 할당값으로 바꾼다.

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18001:127.0.0.1:8001 YOUR_USER@YOUR_GPU_HOST
```

클라이언트 터미널에서 `.env.example`을 `.env`로 복사해 모델 ID와 키를 설정한다. API 키 값은 환경변수/로컬 `.env`에만 넣고, JSON에는 `api_key_env`라는 **변수 이름**만 저장한다. 로컬 서버가 인증을 사용하지 않으면 JSON의 해당 `api_key_env`를 빈 문자열로 둔다. 원격 비-loopback 주소에 인증 키를 보내는 경우 HTTPS가 필요하며, loopback HTTP는 로컬/SSH 터널 용도로 허용한다.

```bash
cp .env.example .env
# .env의 모델 ID·키를 실제 서버 값으로 편집한 뒤:
export CHAT_A_URL=http://127.0.0.1:18001/v1
export CHAT_B_URL=http://127.0.0.1:18001/v1
python3 -m endpoint_batch validate configs/endpoint.example.json --env-file .env
python3 -m endpoint_batch smoke configs/endpoint.example.json --env-file .env --output runs/server-smoke
```

실제 smoke는 **4회 요청**으로 A/B 발화와 A/B 선택지 응답 형식을 확인한다. 정답률이나 언어 능력·GPU 호환성 통과 판정이 아니다. 실패하면 `smoke.json`과 `events.jsonl`을 확인하고 모델 서버의 이미지 입력·모델 ID·문맥 길이·timeout을 점검한다. HTTP 오류 본문이나 인증 헤더는 기록하지 않는다.

### 3. 소규모 실제 배치와 재개

smoke가 성공한 뒤 한 단위부터 실행한다. 완료한 전체 명령은 실제 GPU에서 실행하지 않았으며, 서버 정보가 확정된 후 사용할 예시다.

```bash
python3 -m endpoint_batch plan configs/batch.endpoint.example.json --env-file .env
python3 -m endpoint_batch batch configs/batch.endpoint.example.json --env-file .env \
  --directory runs/local-pilot --limit 1
python3 -m endpoint_batch status --directory runs/local-pilot
# 할당 시간이 남았을 때 같은 설정·소스·디렉터리로 재개:
python3 -m endpoint_batch batch configs/batch.endpoint.example.json --env-file .env \
  --directory runs/local-pilot
```

동시 실행 기본값은1이며 구성의 `batch.max_concurrency`로 정한다. 같은 batch 디렉터리를 쓰는 모든 협력 프로세스가 이 상한을 공유한다. 단위는 언어쌍×반복 회차이고 완료 단위는 재실행하지 않는다. 중단 단위는 이전 attempt를 보존하고 처음부터 다시 실행한다. 단위 내부의 정확한 대화 재개나 원격 계산의 exactly-once를 보장하지 않는다. 재시도·강제 종료·종료 코드·잠금의 운영 조건은 [배치 안내](docs/batch.md)에 있다.

개별 endpoint timeout과 단위의 시도1회에 적용하는 wall timeout은 별도다. 재시도 횟수×시도별 timeout과 대기·종료 비용까지 사용 가능 시간 안에 들어오도록 상한을 직접 설정한다. 관리 프로세스가 강제 종료돼도 자식의 자체 wall timer는 유지된다. endpoint latency는 네트워크·서버 대기·생성을 합한 클라이언트 관측치이며 GPU 계산 시간 자체가 아니다. 모델 크기만으로 시간/처리량을 추정하지 않는다.

## 평가자와 실험 기록

`configs/separate-evaluator.example.json`은 대화 모델과 평가 모델의 URL·모델·키 변수·timeout을 따로 지정하는 예시다. 별도 모델 서버가 동시에 같은 GPU에 올라간다고 가정하지 않는다. URL/모델/선언 revision이 같고 timeout만 다르면 같은 모델로 분류한다. 다른 평가자 모델을 쓰면 점수 수식은 그대로지만 측정 대상이 달라져 `external_evaluator_proxy`로 표시한다.

| 필요한 기록 | 저장 위치 |
|---|---|
| 실험 ID·언어쌍·반복·attempt·상태 | batch.json, 단위 state.json, summary.json/runtime.json의 context |
| 코드 commit·dirty 상태 | 기존 manifest.json의 revision, batch의 created.json |
| 실제 소스와 프롬프트 해시·버전 | runtime.json의 provenance, prompts.json |
| 요청 모델·서버 모델·버전 단서·생성 설정·seed 전송 여부 | events.jsonl의 model_request |
| 대화 원문·평가 개별 응답·점수 | events.jsonl, frozen_captions.json, evaluations.json, metrics.csv |
| 오류·소요 시간·시도 이력 | summary.json, state.json, outcome.json, request latency, stdout/stderr.log |

서버가 제공하지 않는 버전은 null이다. `declared_revision`에 운영자가 확인한 체크포인트 revision을 적을 수 있지만 클라이언트가 가중치를 독립 검증했다는 뜻은 아니다. 모델·서버·문맥 처리에 따라 seed를 지원해도 완전한 재현성을 보장하지 않는다. 모델이 본래 가진 외국어 지식도 이 인프라가 제거하지 않는다.

## 운영진에게 확인할 사항

1. 실제 할당 GPU ID·장치당 남은 VRAM·동시 점유 조건·사용 시간·중단 신호/종료 정책.
2. OS/Python 버전, NVIDIA 드라이버·추론 도구의 해당 GPU 지원, 사용할 정밀도·모델·이미지 처리기·문맥 길이.
3. SSH 접근 호스트·포트 전달 가능 여부·모델 서버의 내부 주소·외부 API로의 outbound HTTPS 허용 여부.
4. 결과 보존 경로·용량·보존 기간·작업 계정의 읽기/쓰기 권한·동일/다른 호스트 간 flock/rename/fsync 지원.
5. OpenAI 호환 **이미지 입력**·실제 모델 ID/체크포인트 revision·인증 방식·seed 지원·서버 자체 동시 요청 상한.

확정 전에도 mock 검사·CLI·결과 기록·동일 호스트 잠금·재개 검증은 사용할 수 있다. 실제 GPU 성능·호환성, 실제 모델 연결, 서버 도구의 설치와 운영은 검증하지 않았다.

## 환경변수 치환의 허용 범위

치환은 endpoint의 아래 네 필드에서 **전체 값이 `${VAR}`인 경우**만 허용한다. 프롬프트 메모·실험/배치 설정·route·임의의 문자열에는 환경변수를 삽입하지 않는다.

| endpoint 필드 | 비밀이 아닌 변수 이름 예시 |
|---|---|
| base_url | CHAT_A_URL, SERVER_BASE_URL |
| model | CHAT_A_MODEL, MODEL_ID |
| timeout_seconds | CHAT_TIMEOUT, EVAL_TIMEOUT_SECONDS |
| declared_revision | MODEL_REVISION |

`api_key_env`는 치환하지 않고 변수 이름으로만 다룬다. 그 이름으로 선언한 자격 증명과 일반적인 KEY/TOKEN/PASSWORD/SECRET 계열 변수는 일반 설정의 치환 대상으로 사용할 수 없다. 알려진 키 값이 literal이나 다른 변수의 별칭으로 일반 설정에 들어가는 경우도 결과 디렉터리/manifest를 만들기 전에 거부한다. 설정을 만든 뒤 키 환경변수가 바뀌어도 저장 직전에 다시 확인한다. 일반 설정용 변수에는 비밀 값을 넣지 않는다. 오류 메시지에 거부된 값을 출력하지 않으며, 안전하지 않은 값을 가짜 모델 ID로 바꾸어 실행하지도 않는다.
