# 단일언어 Transformer 연구 실행 안내

## 연구 목표와 선행 실험

한국어·일본어·영어·스페인어를 각각 학습한 AI를 무작위 초기화부터 독립적으로 만든다. 사전 노출을 통제한 상태에서 두 AI가 대화하며 서로의 언어를 이해하고 생성하는 능력, 새로운 화자·주제·맥락에 적용하는 능력, 모국어 능력의 유지 정도를 측정한다. 모델과 토크나이저는 각 언어의 승인된 학습 문서에서만 훈련한다. 모델 규모는 모국어 대화와 다중 턴 성능을 보고 결정한다.

그림 기반 GRU는 방법론 선행 실험이다. H1 v2는 12개 모델 중 11개가 여섯 지표 각각 90%를 충족했다. `ja-r0`의 `binding_swap`은 75%였으며 `all_twelve_pass`는 `false`였다. Transformer의 대화 능력에는 별도로 사전등록한 평가를 사용한다. 한국어 10M의 작업 #71은 소규모 학습 손실을 측정한 개발 실험이다. [GRU 실험 및 결과](https://github.com/doheyn1008/DoVIS/pull/13) · [작업 #71의 입력·실측·재현 기록](https://github.com/doheyn1008/DoVIS/pull/16)

## 코퍼스 후보와 권리

| 후보 | 언어 | 수집 단위와 확인할 권리 | 근거 |
| --- | --- | --- | --- |
| Wikimedia Wikipedia `pages-articles` 덤프 | ko/ja/en/es | 우선 검토할 대량 산문. 승인된 문서 리비전만 추출한다. 저자·리비전, 출처, 라이선스, 가공 내용을 기록하고, 가공한 텍스트를 배포할 때의 표시·동일조건을 확인한다. 외부 인용, 호환되지 않는 가져온 문서, 번역 문서는 격리한다. | [덤프 목록](https://dumps.wikimedia.org/backup-index.html) · [이용 약관](https://foundation.wikimedia.org/wiki/Terms_of_Use) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Wikisource | ko/ja/en/es | 작품과 판본·번역자 단위의 후보. 원작·번역·편집·주석의 권리와 이용 지역을 각각 확인하고, 서로 다른 언어로 출판된 같은 작품은 공통 계열로 묶는다. 문어·시대 편향을 따로 집계한다. | [Wikisource 저작권 정책](https://en.wikisource.org/wiki/Wikisource:Copyright_policy) |
| Project Gutenberg | en/es | 원어 현대 산문이나 대화가 많은 작품의 후보. 권리 표지와 대상 지역의 공개영역 여부, 전자책별 예외와 Project Gutenberg 상표 조건을 확인한다. 번역본과 여러 판본은 공통 계열이다. | [Project Gutenberg 이용 허락](https://www.gutenberg.org/policy/license.html) |
| 青空文庫 | ja | 일본어로 쓰인 원작 산문의 후보. 작품 카드에서 저작권 소멸 여부 및 권리자의 사용 조건을 확인한다. 현대 대화만 따로 늘리는 대신, 시대와 문체가 평가에 미치는 영향을 기록한다. | [青空文庫 안내](https://www.aozora.gr.jp/guide/aozora_bunko_hayawakari.html) |
| 직접 모집하거나 작성하는 자연 대화 | ko/ja/en/es | 언어별 독립 제작을 우선한다. 동의 범위, 삭제 요청 처리, 이용 허락, 개인 식별 정보 검수 후 학습으로 가져온다. 웹 덤프에서 구하기 어려운 되묻기·일정 조율·오해 정정을 보강한다. | 자체 원문·동의와 검수 기록 |
| FineWeb2 | ko/ja/en/es 후보 탐색 | 언어별 웹 문서의 분포를 알아보는 자료. 개별 문서의 권리와 원문 출처를 재검토하기 전에는 학습에서 제외한다. 데이터베이스 라이선스와 문서별 권리 근거를 별도로 기록한다. | [FineWeb2 데이터 카드](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) |

Wikipedia는 설명·서술 자료를 확보하는 출발점이다. 일상 대화 목표를 위해 직접 만든 대화의 비중과 맥락 다양성을 기록한다. 중복과 오염을 줄이기 위해 번역 병렬 코퍼스, 학습 허락 확인이 어려운 자막·포럼 복제본, 검수 없는 웹 크롤을 초기 학습에서 제외한다. Wikipedia 간 공유 계열에는 Wikidata QID를 사용하고, 같은 저작물의 판본·번역 및 같은 원천의 파생 문단은 추가 계열 키를 붙인다. QID가 확인되지 않는 항목의 계열을 원문과 검수 기록으로 확인한다. [Wikidata 데이터 접근 및 sitelink](https://www.wikidata.org/wiki/Wikidata:Data_access/en)

## 데이터 수집과 오염 통제

1. 먼저 언어별로 평가 문항을 독립 작성하고 `dev`와 `test` 계열을 고정한다. 동일한 작품·기록·화자와 같은 상황을 바꿔 쓴 문항에는 같은 계열을 부여한다. 평가 원문·정답·루브릭은 권한이 제한된 경로에 두고 토크나이저·학습 실행에는 넘기지 않는다.
2. 출처 URL, 배포 식별자, 아카이브 SHA256, 허용 리비전·문단, 검수자, 권리와 출처 호스트를 고정한다. `download`는 허용한 크기와 고정 SHA256을 확인하고, `extract-wiki`는 특정 리비전에 대한 권리 기록이 있는 산문을 변환한다. 템플릿·미디어·인용 마크업을 걷어내며 눈에 띄는 번역·인용 표기가 있는 문서는 제외한다. 다른 출처에서도 같은 JSONL 형식을 사용한다.
3. `prepare`가 문장과 겹치는 128자 구간의 문자 체계·fastText 판별과 모호한 라벨을 검사한다. 초기 구현은 신뢰도 0.9, 차점과의 차이 0.2를 요구한다. 판별기가 차점을 반환하지 않으면 별도로 고정한 공식 압축 모델에 한해 남은 확률 질량의 상한으로 차점을 대신하고, 다른 모델은 해당 구간을 격리한다. 언어 판별 가중치는 데이터 검사 프로세스에만 사용한다. 승인 코퍼스와 별도의 원어민 표본에서 특히 영·서 혼입과 짧은 인용의 누락률·정상 문장 격리율을 언어·출처별로 확인한다. 이 값은 판별기 출력의 기준이며 본문 오염의 확률 보장은 아니다. [fastText 식별 모델](https://fasttext.cc/docs/en/language-identification.html) · [MediaWiki 파서](https://github.com/earwig/mwparserfromhell)
4. SQLite에서 평가 계열 및 두 언어 이상에서 확인된 공통 계열을 먼저 제거한다. 정규화한 문자 8-gram으로 평가 문구·선택지·답·루브릭의 삽입을 검출한다. 긴 문구는 64자 창을 겹쳐 검사한다. 기준은 보호 문구의 80% 포함 또는 동일 문자열이다. 학습 문서끼리는 완전 중복과 Jaccard 0.8 이상을 제거한다. 정렬한 접두부로 후보를 추린 뒤 실제 교집합을 확인한다. 이 단계는 의미가 같은 새 글이나 검수에서 빠진 번역을 자동으로 보증하지 못하므로 번역·파생 계열을 릴리스 권리 기록에 포함한다.
5. `tokenize`가 승인된 해당 언어의 train shard만 다시 해시 검증한다. 시드 17의 최대 25만 문서 표본에서 8,192개 SentencePiece BPE를 초기화부터 학습한다. 학습 표본 SHA256, 토크나이저, 전체 문서의 토큰 shard, byte fallback 사용량을 기록한다. 공통 토크나이저, 외부 어휘·병합 규칙, 평가 입력은 학습하지 않는다. byte fallback은 외국어 노출 후 처음 받은 바이트를 표현하기 위한 장치다. 사전 어휘 학습이나 번역 대응관계를 제공하지 않는다. [SentencePiece](https://github.com/google/sentencepiece)

리비전 승인 JSONL의 각 줄에 `page`, `revision`, `training_approved: true`, `groups`, `review`가 필요하다. 생성된 문서 JSONL에는 `id`, `language`, `groups`, `revision`, `reference`, `text`가 있으며 `groups`는 `wikidata:Q…`, `work:…`처럼 이름 공간을 붙인다. 릴리스 JSON은 `version: 1`, `purpose: "research"`, `protected: {"path", "sha256"}`, `shards`를 가진다. shard 항목에는 `id`, manifest 기준 상대 `path`, `sha256`, `language`, `origin`, 허용된 `reference_hosts`, `license`, `license_url`, `review`, `training_approved: true`가 필요하다. 문서의 HTTPS 출처 호스트가 승인 목록에 있어야 한다. 지원하는 권리 표지는 `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `PUBLIC-DOMAIN-REVIEWED`이다.

준비 작업의 디스크 예산에는 원본 압축 파일, 정제 JSONL, 토큰 ID 외에 실행 중인 SQLite 색인과 임시 출력이 포함된다. 한국어 10M 개발 규모만 사용해 언어·출처별 1차 표본의 통과율, 색인 증가량, 디스크와 CPU 처리량을 먼저 측정한다. 선택한 shard를 다시 빌드할 때 같은 버전·순서·고정 해시를 이용한다.

## 모국어 능력 평가

| 단계 | 측정 대상 | 점수와 관찰 |
| --- | --- | --- |
| 기초 | 모국어 이해, 문법과 최소대립, 의미·부정·역할·함의 | 문항별 exact/choice 정확도와 분모. 언어에 맞는 입자·격·시제·일치 현상을 따로 본다. |
| 산출 | 자유 문장 생성, 일상 질의응답, 근거가 있는 짧은 추론 | 답을 명확히 고정할 수 있는 경우 exact. 유창성·문법·의미·근거는 독립 원어민 채점자가 1–5점으로 판단한다. |
| 상호작용 | 앞 턴 정보 유지, 모호하면 되묻기, 오해 인지와 정정, 주제가 바뀐 대화 | 실제 이전 생성 답변을 후속 입력에 붙인다. 기억 문항은 정답 여부, 대화는 정정·일관성·자연스러움을 평가한다. 새 화자·관계·목표·맥락은 별도 계열로 묶는다. |

동일 문항·디코딩·토크나이저로 학습 전과 체크포인트의 지표와 생성 예시를 비교한다. `lm_text`가 있는 경우 별도로 held-out 토큰 가중 NLL 및 perplexity를 계산한다. 자동 채점은 형식 오류와 내용 오류가 합쳐질 수 있어 실제 생성문도 확인한다. 원어민 표본은 체크포인트 정보를 가리고 평가한다. 1점은 실패 또는 무관, 3점은 일부 달성, 5점은 일관되고 완전한 달성으로 정의하고, 세부 기준과 채점자 간 일치도를 릴리스마다 기록한다. 평가 보고서는 정답률과 사람 점수, 미채점 수, 누락 능력, 문맥 잘림을 구분한다. 같은 tokenizer를 쓰는 체크포인트에서만 perplexity를 직접 비교한다.

평가 JSONL 각 줄에 `id`, `family`, `reference`, `language`, `split`, `stage`, `skill`, `turns`를 둔다. 각 턴은 `user`, `scoring`에 따라 `answers`, `choices`와 1부터 시작하는 `correct`, 또는 `rubric`을 가진다. 첫 턴 부담 없이 대화를 이어가려면 `context_only`를 쓴다. `lm_text`는 선택적인 별도 원어 문장이다. 사람이 매긴 점수는 `item`, `turn`, `rater`, `checkpoint_sha256`, `reply_sha256`, `scores`를 통해 원문에 묶인다. 보호 테스트는 모델·분할·실험계획 동결 후 단일 체크포인트에 `--split test --release-test`로 사용한다. 개발 비교는 `dev`로 수행한다.

## 두 AI의 자유 대화와 상호 학습

- 동일한 네 언어 릴리스에서 각자 원어로 초기 학습을 마친, 서로 다른 언어·토크나이저의 체크포인트를 연다. 각 에피소드는 중립적인 숫자 사건 ID와, 자기 언어로 작성한 비공개 목적·관찰을 두 모델에 각각 준다. 예를 들어 분실물의 특징과 마지막 본 장소를 두 모델의 사적 단서로 나누면 자유롭게 질문하거나 추측할 필요가 생긴다.
- 두 모델은 라운드 시작 시 같은 공개 대화 이력을 보고 각자 자유 문자열을 생성한다. 누구의 이력에도 상대의 비공개 단서, 평가 문항, 번역, 정답을 넣지 않는다. 라운드가 끝나면 두 메시지를 공개하고, `online`의 두 모델은 상대가 생성한 문자열만 다음 토큰 예측으로 각자 갱신한다. `frozen`은 동일 초기 체크포인트와 사건을 써서 대화 중 갱신 효과를 비교한다. 발화량·내용은 적응에 따라 달라질 수 있어 동일 노출량으로 해석하지 않는다.
- 원본과 온라인 적응 체크포인트를 SHA256과 함께 구별해 보관한다. 두 방향의 수신 문자·토큰, 생성 원문, context truncation, 처리 손실을 저장한다. 정답을 학습에 공급하지 않고, 별도 `--transfer` 평가의 사전·사후 점수와 L1 유지도를 본다. 새 상대·새 목적에서 이해·자유 생성·맥락상 정정을 평가하며, 결과는 에피소드·계열 단위로 보고한다. 실제 사후 언어 능력 향상은 이러한 비교로 검증한다.
- 첫 검증은 하나의 적격 언어 쌍과 `online`/`frozen` 두 조건으로 충분하다. 동시 적응이 기술적으로 작동한다는 것, 대화가 목표에 맞다는 것, 새 맥락에 전이된다는 것을 별도 결과로 기록한다. 시각 단서가 필요한 후속 실험에서는 같은 사건을 가리키는 실제 이미지와 각자의 관찰을 붙일 수 있도록 입력 경계를 유지한다.

시나리오 JSONL의 각 줄에 `id`, `family`, 숫자 중심 `event`, 그리고 두 언어 키의 `private`를 사용한다. 연구 시나리오에는 코퍼스와 동일한 잠금 판별기로 private 문장을 점검하고, 평가 계열 및 본문과의 중복을 차단한다. 양방향 업데이트 전의 상태를 같이 유지하려면 라운드 단위 자료만 완성된 결과로 읽는다.

## Reboot 자원 산정

실측은 동일한 RTX 2080 Ti에서 기존 10M만 해당한다. #67은 합성 FP16, 문맥 512, microbatch 1, 누적 16으로 **60,036 토큰/초**, 할당 피크 **304,774,144 B**, 예약 피크 **352,321,536 B**, 정상 GradScaler 건너뜀 **0회**였다. #71은 실제 한국어 소규모 FP32, 문맥 256, microbatch 1, 누적 4로 학습 131,072 토큰, 업데이트 루프 **30,161 토큰/초**, 해당 구간 **4.35초**였다. #71에는 VRAM 계측값이 없다. 이 숫자는 평가·큐·쓰기 시간을 포함하는 서버 완료 시간으로 사용할 수 없다. [#67 기록](https://github.com/doheyn1008/DoVIS/pull/14) · [#71 기록](https://github.com/doheyn1008/DoVIS/pull/16)

아래는 모델 하나의 이론적 시나리오다. 20 토큰/파라미터를 비교 예산으로 잡고 FP32, 문맥 256, microbatch 1, 누적 4를 가정한다. VRAM은 파라미터·gradient·Adam 상태 `16P`, 레이어·로짓·dense attention 활성화 예산과 1 GiB 여유를 포함한다. FLOP은 `D × (6P + 12LHS)`이며, 시간 열은 유효 2 / 5 / 10 TFLOP/s로 나눈 순수 계산 시간이다. 파일은 GB, GPU 메모리는 GiB 단위다. [연산과 데이터 배분 근거](https://arxiv.org/abs/2203.15556)

| 프로파일 | 정확 파라미터 수 | 기준 토큰 | 추정 VRAM | 2 / 5 / 10 TFLOP/s (시간) | FP32 가중치 / Adam 재개 (GB) | 재개 5개 + 토큰 ID (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10M | 10,130,688 | 202,613,760 | 1.27 GiB | 1.9 / 0.8 / 0.4 | 0.041 / 0.122 | 1.01 |
| 50M | 49,166,848 | 983,336,960 | 2.03 GiB | 43.3 / 17.3 / 8.7 | 0.197 / 0.590 | 4.92 |
| 100M | 99,434,880 | 1,988,697,600 | 2.97 GiB | 175.1 / 70.0 / 35.0 | 0.398 / 1.193 | 9.94 |
| 300M | 299,351,040 | 5,987,020,800 | 6.39 GiB | 1,553.7 / 621.5 / 310.7 | 1.197 / 3.592 | 29.94 |

문맥 512의 추정치는 각각 1.43 / 2.44 / 3.65 / 7.67 GiB다. 두 RTX 2080 Ti는 각각 11 GB 제품이며 #67에서 장치가 보고한 용량은 11,347,623,936 B였다. 코드는 프로세스마다 GPU 한 장을 사용하므로 다른 언어의 독립 작업을 병렬로 돌릴 수 있다. 동아리 서버의 기종·할당 정책을 확인하기 전에는 해당 서버의 시간을 확정하지 않는다. 각 후보의 짧은 벤치마크로 최대 allocated/reserved, 지연과 처리량을 측정한 뒤 메모리와 시간 예산을 갱신한다. 20P는 비교용 출발점이며 규모·학습량은 모국어 능력과 오염 검수를 통과한 토큰 공급량으로 선택한다. 체크포인트 저장, 검수와 CPU 입출력은 표의 추가 비용이다.

## CPU 검증과 추후 실행 명령

Python 3.12 검증 환경의 CPU PyTorch, SentencePiece 0.2.3, matplotlib 3.10.8, mwparserfromhell 0.7.2를 사용한다. 연구 자료를 준비할 때는 `fasttext` 0.9.3과 별도로 승인한 판별기 파일의 SHA256을 사용한다. CPU CI는 해시를 고정한 공식 fastText 압축 판별기에 새로 쓴 합성 문장만 넣어 추론을 검증한다. SHA 인수에는 수집·검수 시 별도로 고정한 값을 준다. 파일이 있는지만 확인하며 즉석에서 해시를 재발급하는 흐름을 쓰면 검수 기준점을 잃는다. [fastText 판별기 파일 및 라이선스](https://fasttext.cc/docs/en/language-identification.html)

```bash
cd /data/users/"$USER"/DoVIS/experiments/monolingual-transformer
export PYTHONPATH="$PWD/src:$PWD/../neural-device"
python -m unittest discover -s tests -v
python -m dovis_lm.study resources > resource-plan.json

python -m dovis_lm.study download "$DUMP_URL" "$DUMP_SHA" \
  --max-bytes "$DUMP_MAX_BYTES" --output "$DUMP_FILE"
python -m dovis_lm.study extract-wiki --dump "$DUMP_FILE" "$DUMP_SHA" \
  --clearance "$REVIEWED_REVISIONS" "$REVIEWED_SHA" --language ko --output "$EXTRACTED_KO"
python -m dovis_lm.study prepare --manifest "$RELEASE_MANIFEST" "$RELEASE_SHA" \
  --lid "$LID_MODEL" "$LID_SHA" --output "$STUDY/corpus"
for language in ko ja en es; do
  python -m dovis_lm.study tokenize --corpus "$STUDY/corpus" "$CORPUS_RECEIPT_SHA" \
    --language "$language" --output "$STUDY/token-$language" || break
done
```

실험에 쓸 릴리스가 준비된 이후의 순서다. 합성 벤치마크로 장치 한계를 먼저 확인하고, 별도 허용을 받은 경우에만 실제 자료로 짧은 10M 개발 실행을 한다. 각 출력 경로는 새로 지정한다.

```bash
gpu-run --gpus 1 --time 00:15:00 env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m dovis_lm benchmark --profile 10m --context 256 --batch 1 --accumulate 4 \
  --precision fp32 --warmup 10 --steps 50 --device cuda --allocated-gpu \
  --output "$STUDY/bench-10m-256.json"

gpu-run --gpus 1 --time 00:15:00 env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m dovis_lm.study train --tokens "$STUDY/token-ko" "$KO_TOKEN_SHA" \
  --profile 10m --context 256 --batch 1 --accum 4 --seed 17 --steps 128 --every 32 \
  --device cuda --allocated-gpu --output "$STUDY/ko-10m-128-a"

python -m dovis_lm.study evaluate-run --run "$STUDY/ko-10m-128-a/run.json" "$RUN_SHA" \
  --protected "$PROTECTED_ITEMS" "$PROTECTED_SHA" --tokenizer "$STUDY/token-ko/tokenizer.model" \
  --language ko --split dev --plot --output "$STUDY/ko-10m-128-dev-a"

# 냉동·온라인 조건은 같은 부모 체크포인트에서 매번 새 프로세스로 연다.
for mode in frozen online; do
  python -m dovis_lm.study interact --left "$KO_CKPT" "$KO_CKPT_SHA" \
    --left-tokenizer "$STUDY/token-ko/tokenizer.model" --right "$JA_CKPT" "$JA_CKPT_SHA" \
    --right-tokenizer "$STUDY/token-ja/tokenizer.model" \
    --protected "$PROTECTED_ITEMS" "$PROTECTED_SHA" --scenarios "$SCENARIOS" "$SCENARIOS_SHA" \
    --lid "$LID_MODEL" "$LID_SHA" --rounds 6 --max-new 24 --mode "$mode" \
    --output "$STUDY/ko-ja-$mode-a" || break
done
```

`evaluate-run --plot`은 `timeline.csv`, `loss.png`, `skills.png`, `skills.json`, `examples.html`을 생성한다. 여러 세그먼트 또는 독립 채점 결과를 붙일 때는 `plot --run PATH SHA256`과 `--evaluation PATH SHA256`을 경로마다 반복한다. 체크포인트 SHA와 평가지·단계·언어·분할·생성 길이가 일치해야 한다. 이 산출물에는 실제 평가 지문과 발화가 있으므로 개인정보·권리·평가 접근 정책이 허용한 위치에만 보관한다. 대화 이후에는 `evaluate`에 변경 전·후 체크포인트를 개별 지정하고 상대 언어에는 `--transfer`를 추가한다.

학습이 끊기면 기존 실행의 마지막 완료 행에 있는 체크포인트와 SHA256을 쓰고 원래 설정으로 `train --resume PATH SHA256 --steps 누적목표 --output 새_경로`를 실행한다. 같은 환경, 데이터, 파라미터, 고정 토큰 순서와 RNG·Adam 상태를 확인한다. 새 경로에 프로세스의 보고서와 실패 사유를 남기므로 첫 실행과 이어서 감사할 수 있다. 각 체크포인트 단계에서 shard의 SHA를 다시 읽는 비용은 데이터·시간 계획에 포함한다. 긴 작업은 이 명령을 절대 경로의 체크아웃과 venv를 지정한 스크립트로 저장한 뒤 다음처럼 제출한다. 서버가 작업을 인수하면 SSH 종료와 무관하게 진행된다. [DoVIS Reboot 작업 안내](../../neural-device/README.md)

```bash
mkdir -p "$STUDY/logs"
gpu-submit --gpus 1 --time 02:00:00 --output "$STUDY/logs/train-%j.log" "$STUDY/train-ko.sh"
```

## 문헌과 구현 참고

| 연구 | 이 실험에 반영할 내용 |
| --- | --- |
| [BabyLM](https://arxiv.org/abs/2301.11796) · [TinyStories](https://arxiv.org/abs/2305.07759) | 데이터량을 고정하거나 어휘·장르를 통제해 작은 모델의 능력을 본다. 제한된 이야기 작성 성공과 자연스러운 다중 턴 대화를 별도 과제로 평가한다. |
| [A single child's grounded language input](https://doi.org/10.1126/science.adi1374) | 실제 경험과 동시 발화의 연결을 모사할 때 장면·시간·발화 출처를 기록한다. 사람 데이터의 범위와 모델 학습 조건을 대조한다. |
| [Pires et al.의 언어 간 전이](https://arxiv.org/abs/1906.01502) | 혼합 코퍼스에서 얻은 사전 전이와 새 노출 이후 획득을 구분한다. 첫 대화 이전부터 상대 언어의 기초·생성 성능을 기록한다. |
| [Lazaridou et al.의 다중 에이전트 언어 게임](https://arxiv.org/abs/1612.07182) · [Chaabouni et al.의 구성성과 일반화](https://arxiv.org/abs/2004.09124) | 공동 목표가 상호작용을 유도하도록 한다. 관찰된 발화와 미노출 맥락의 정확도를 같이 수집해 에피소드 성공과 일반화를 구분한다. |
| [Deal or No Deal](https://arxiv.org/abs/1706.05125) | 서로 다른 사적 정보와 공유 목표가 있는 대화 설계에 참고한다. 실험에서는 자유 발화의 근거·추측·정정을 평가한다. |
| [Chinchilla](https://arxiv.org/abs/2203.15556) · [SmolLM2](https://arxiv.org/abs/2502.02737) | 모델 크기와 데이터량을 함께 조정한다. 실제 정제 토큰의 공급량과 모국어 평가를 다음 규모 선택에 사용한다. 공개 모델 가중치는 이 실험의 출발점으로 사용하지 않는다. |

구현 참고의 우선순위는 평가 입력·버전 기록 방식, 언어별 최소대립, 작은 학습 루프 및 상호작용 프로토콜이다. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [BLiMP](https://github.com/alexwarstadt/blimp) · [KBLiMP](https://github.com/kusonglab/kblimp) · [JBLiMP](https://github.com/osekilab/JBLiMP) · [MultiBLiMP](https://github.com/jumelet/multiblimp) · [nanoGPT](https://github.com/karpathy/nanoGPT) · [EGG](https://github.com/facebookresearch/EGG)
