# 첫 GPU 연결 파일럿: 한·일 한 쌍, 한 회차

현재 상태는 **서버 정보 미정 / 실제 모델·GPU 실행 전**이다. 이 준비는 기존 고정 가중치 endpoint 프로토콜을 실제 서버에서 검증하기 위한 것이며, 모국어 학습·파인튜닝·언어 거리 본실험이 아니다. 원래 프롬프트, 그림, 선택지 파서, 원정답률/우연 보정 계산을 유지한다.

설정과 상한은 `configs/pilot.ko-ja.preparation.json`에 고정한다. 실제 endpoint 템플릿과 mock은 같은 실험·route·배치 조건을 사용한다. 바뀌는 것은 모델 호출 대상이다. 모델과 GPU를 아직 선택하지 않았으므로 메모리 적재 가능성, dtype 호환성, 실행 시간을 검증한 것으로 표시하지 않는다.

| 조건 | 준비한 값 |
|---|---|
| 언어쌍 / 반복 | 한국어 A·일본어 B / 1회차 |
| 자료·대화·평가 seed | 각각7; 서버 생성 seed는 지원 확인 전 전송하지 않음 |
| 공유 장면 노출 | 2회, 총 발화4개 |
| 평가 | 0·1·2회마다 기존4지선다를 양방향으로4개씩 |
| 조기 종료 / 정확도 합격선 | 끔 / 없음. 메커니즘·기록 검사 목적 |
| 실험 단위 / 총 동시 실행 | 1개 / 1개 |
| smoke | 별도4회 요청; 이해도 점수를 만들지 않음 |
| 1회 시도의 요청 상한 | 36회 = 고정 발화8 + 평가24 + 대화4 |
| 전체 시도 상한 | 중단·실패 포함2회. 완료 단위는 건너뜀 |
| smoke 포함 총 요청 상한 | 76회 = smoke4 + 36×2; 수동 smoke 반복은 별도 사용량 |
| 시도별 wall timeout | 600초. 예측 실행 시간이 아닌 클라이언트 상한 |

서버가 수락한 뒤 timeout된 요청의 실제 계산 종료나 과금을 클라이언트가 확정할 수는 없다. 위 수치는 이 계획의 요청 횟수 상한이며 GPU 처리량 예측이 아니다. 할당 시간은 smoke의 endpoint timeout, 최대2회 wall timeout, 재시도 대기·파일 저장·프로세스 종료 비용을 함께 감당해야 한다. 시간과 GPU가 미정인 상태에서는 실제 호출을 시작하지 않는다.

## 서버 없이 완료할 확인

```bash
cd experiments/endpoint-batch
python -m endpoint_batch doctor --directory runs/pilot-filesystem
python -m endpoint_batch smoke configs/pilot.ko-ja.mock.json --output runs/pilot-mock-smoke
python -m endpoint_batch batch configs/pilot.ko-ja.mock.json --directory runs/pilot-mock
# 완료 결과를 다시 실행하지 않는지 확인:
python -m endpoint_batch batch configs/pilot.ko-ja.mock.json --directory runs/pilot-mock
python -m endpoint_batch status --directory runs/pilot-mock
```

mock 성공은 구성·저장·재개 장치의 검증이며 언어 이해나 GPU 호환성 결과가 아니다. mock 기록을 실제 모델 기록으로 바꾸어 해석하거나 덮어쓰지 않는다. SIGTERM/SIGKILL·실패 재시도와 orphan worker 시간 상한은 기존 GPU 없는 회귀 검사로 확인한다.

## 실제 서버 정보가 확보된 뒤

아래 정보가 먼저 필요하다. 값을 추정해서 채우지 않는다.

- 실제 할당 GPU 한 장의 ID·모델·남은 VRAM, 사용 시작/종료 시간과 중단 정책.
- SSH 접속/터널과 모델 서버의 내부 URL·실제 모델 ID·가능하면 체크포인트 revision.
- 해당 GPU에서 선택한 추론 도구·정밀도·문맥/이미지 입력 지원 및 서버 동시 요청 제한.
- 결과 보존 경로와 POSIX flock/rename/fsync 지원. 서로 다른 호스트의 잠금은 별도 실측.

1. [README](../README.md)의 서버/클라이언트 분리 절차로 엔드포인트를 준비한다. GPU 메모리를 합산하지 않는다.
2. `.env`에 주소·모델·키를 설정하고 JSON의 literal은 고정한다. 키 값은 결과에 넣지 않는다. 인증 없는 서버라면 `api_key_env`를 빈 문자열로 설정한 별도 버전을 사용한다.
3. 실제 모델·timeout·seed 지원을 확인한 뒤 resolved plan을 저장한다. 조정이 필요하면 실행 전 설정 파일을 새 버전으로 보존하며 기존 결과와 혼합하지 않는다.
4. 4회 요청 smoke가 통과한 뒤 한 단위만 실행한다. 낮은 정답률을 이유로 문항·프롬프트·점수 기준·시도를 사후 교체하지 않는다.

```bash
# 아래 실제 endpoint 명령은 서버 정보가 확보된 뒤에만 실행한다.
mkdir -p runs
python -m endpoint_batch validate configs/pilot.ko-ja.example.json --env-file .env
python -m endpoint_batch plan configs/pilot.ko-ja.example.json --env-file .env > runs/first-gpu-resolved-plan.json
python -m endpoint_batch smoke configs/pilot.ko-ja.example.json --env-file .env --output runs/first-gpu-smoke
python -m endpoint_batch batch configs/pilot.ko-ja.example.json --env-file .env --directory runs/first-gpu-pilot
# 중단됐다면 동일한 설정·코드·디렉터리에서 남은 시도 예산 안에 재개:
python -m endpoint_batch batch configs/pilot.ko-ja.example.json --env-file .env --directory runs/first-gpu-pilot
python -m endpoint_batch status --directory runs/first-gpu-pilot
```

## 결과를 확인하는 기준

smoke는4회 요청과 선택지 응답 형식만 확인한다. 배치는 단위1개가 completed인지, 언어쌍·반복·seed·실제 요청/응답 모델 정보·오류·시간·원문·6개 방향별 평가점이 남았는지 확인한다. 실패/timeout/중단을 완료로 계산하지 않고, 다시 실행해도 완료 attempt가 추가되지 않아야 한다. 정확도가 올랐는지는 파일럿 성공 조건이 아니다.

정상 완료 후 실제 자원 사용과 실패 원인을 보고서에 정리하고, 가능한 예산 안에서 반복·언어쌍을 확장하는 별도 계획을 세운다. 모델의 기존 외국어 지식과 문맥 적응을 구분하며 이 작은 파일럿에서 언어 유사도나 일반 모국어/L2 습득 결론을 내리지 않는다.
