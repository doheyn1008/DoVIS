# 배치 실행과 재개

Python3.11+와 POSIX `flock`·원자적 rename·fsync를 지원하는 결과 파일시스템이 필요하다. Docker, sudo, Slurm, GPU는 클라이언트에 필요하지 않다. 서버 환경이 아직 미정이므로 파일 잠금의 실제 지원을 운영진에게 확인한다. 같은 서버의 여러 프로세스를 GPU 없이 검증했으며, 서로 다른 호스트의 공유 파일시스템 잠금은 실제 환경에서 별도 확인해야 한다. 지원하지 않는 환경에서는 잠금 없이 실행하지 않고 오류로 중단한다.

```bash
cd experiments/endpoint-batch
python -m endpoint_batch plan configs/batch.mock.json
python -m endpoint_batch batch configs/batch.mock.json --directory runs/first --limit 1
# 종료 코드2: 실패 없이 일부 단위가 남아 있음
python -m endpoint_batch status --directory runs/first
python -m endpoint_batch batch configs/batch.mock.json --directory runs/first
```

예시는3개 언어의 unordered 언어쌍3개×반복2회=6개 작업이다. 한 작업은 기존 실험의 양방향 곡선을 모두 포함한다. `--limit 1`은 한 단위 완료 후 멈추는 확인용 옵션이다. 동일한 명령/디렉터리로 다시 실행하면 완료 결과의 상태·요약 SHA를 확인하고 건너뛴다. `Ctrl+C`나 SIGTERM에서도 완료 단위는 보존한다. 중단된 단위 내부는 처음부터 새 attempt로 실행하고 이전 attempt의 원문·평가·부분 결과는 그대로 둔다. 모델 가중치나 대화 중간 상태의 정확한 재개를 주장하지 않는다.

`batch` 설정:

| 항목 | 기본값 | 의미 |
|---|---:|---|
| languages | A/B의 언어 | 중복 없는 기존 지원 언어 목록 |
| repeats | 1 | 쌍마다 반복할 문맥 경험 수 |
| seeds | 실험 seed+104729×반복 | 반복마다 고유 seed. 지정 시 repeats와 길이가 같아야 함 |
| max_concurrency | 1 | 같은 batch 디렉터리를 공유하는 모든 협력 프로세스의 총 실행 슬롯 수 |
| max_attempts | 2 | 중단/실패를 포함하는 단위당 총 시도 상한. 최대5 |
| unit_timeout_seconds | 3600 | 단위의 시도1회에 적용하는 wall timeout. 개별 endpoint timeout과 별도 |
| retry_delay_seconds | 1 | transient 오류 뒤 다음 attempt 전 대기 |

seed는 원래 `ExperimentConfig.seed`에 전달한다. 명시적인 scene_split/dialogue/evaluation seed가 없으면 원래 실행기처럼 해당 무작위 과정들도 함께 바뀐다. 분할을 고정하려면 `experiment.scene_split_seed`를 명시한다. 문맥 경험 반복은 새로 학습한 독립 L1 모델의 반복이 아니다.

timeout·연결 실패·HTTP408/429/5xx만 제한적으로 재시도한다. HTTP400/401, 설정 오류, 잘못된 응답·잘린 생성은 자동 재시도하지 않는다. 파싱 불가능한 평가 선택지는 원래대로 오답이며 분모에서 빼거나 재질문하지 않는다. 실패·시간 초과·중단은 completed로 기록하지 않는다. 재실행하더라도 시도 상한을 초기화하지 않으므로 실패 루프가 생기지 않는다.

클라이언트에는 요청별 자동 재시도가 없다. 재시도는 **실험 단위 전체의 별도 attempt**다. timeout된 HTTP 요청이 원격 서버에서 실제로 취소됐는지·과금됐는지는 클라이언트가 보장할 수 없다. 해당 요청·attempt는 보존하며 원격 계산의 exactly-once 실행을 주장하지 않는다.

## 여러 프로세스와 강제 종료

같은 설정·같은 결과 디렉터리로 여러 프로세스를 실행할 수 있다. 결과 디렉터리의 `batch.json`이 구성/소스/프롬프트/작업 ID를 고정하고, 단위 잠금과 공유 슬롯 잠금이 중복 실행·파일 충돌·동시 실행 상한 초과를 막는다. 단위마다 별도 attempt 디렉터리와 stdout/stderr·원자적 상태 파일을 사용한다. 여러 프로세스가 하나의 aggregate 파일을 경쟁해서 덮어쓰지 않으며 `status`가 현재 상태를 읽어 집계한다.

관리 프로세스가 SIGKILL돼도 자식 작업은 상속한 잠금을 종료할 때까지 유지한다. 시간 기반 lease 만료나 PID만으로 활성 작업을 강제로 재점유하지 않는다. 작업이 성공 결과를 남기고 관리 프로세스만 종료된 경우 다음 실행이 그 결과를 검증해 채택한다. 작업도 종료됐고 성공 결과가 없으면 interrupted로 남기고 시도 상한 안에서 새 attempt를 수행한다.

자식 작업도 자체 wall timer를 가지므로 관리 프로세스만 강제 종료돼도 시도의 시간 상한은 유지한다. 타이머를 새 시도마다 적용하므로 전체 배치 예산은 시도 상한×시도별 timeout과 재시도 대기·파일 저장/프로세스 종료 비용을 함께 고려한다. 원격 서버에서 이미 실행 중인 요청의 실제 종료 시점은 별도다.

**실행 중인 lock 파일이나 결과 디렉터리를 지우지 않는다.** 프로세스가 종료되면 커널이 잠금을 해제한다. 서로 다른 디렉터리, 서로 다른 사용자의 무관한 작업, 모델 서버 자체의 요청 수는 이 배치의 동시 실행 제한 대상이 아니다. 공용 GPU 할당과 서버 요청 상한은 운영진과 별도로 맞춘다.

설정/실험 소스/프롬프트를 바꾸면 기존 디렉터리로 혼합 실행하지 않고 거부한다. 새 실험 디렉터리를 지정한다. 키 값만 환경변수에서 교체하는 것은 계획 파일에 비밀 값을 넣지 않으므로 기록에 노출되지 않는다.

## 기록 구조

```text
batch.json / created.json
slots/
units/<task_id>/state.json
units/<task_id>/attempt-0001/spec.json
units/<task_id>/attempt-0001/outcome.json
units/<task_id>/attempt-0001/stdout.log / stderr.log
units/<task_id>/attempt-0001/runs/<run_id>/
```

실험 ID는 해시 기반이고 각 단위는 언어쌍·반복 번호·seed를 포함하는 독립 ID를 갖는다. 각 attempt의 `runtime.json`, 기존 `manifest.json`, 프롬프트·대화·평가 파일에 코드 commit/dirty 상태와 실제 소스 해시, 요청/응답 모델 정보, 생성 설정, 오류, 시간과 문맥을 남긴다. 서버 미제공 버전과 독립 확인하지 않은 가중치 revision은 미확인으로 남긴다. 결과는 기존 summary/evaluations/metrics/events 형식과 함께 보존한다.

종료 코드는0=전 단위 완료,1=실패/timeout/중단 단위 존재,2=미실행 또는 다른 프로세스가 실행 중,130=현재 관리 프로세스가 중단 신호를 받음이다. `status`는 상태 조회 성공 시0을 반환한다.
