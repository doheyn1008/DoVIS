# 외부 API / 로컬 모델 공통 실험 클라이언트

[배치·중단·재개 사용법](docs/batch.md)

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
