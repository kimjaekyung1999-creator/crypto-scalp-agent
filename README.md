# scalp-agent: 암호화폐 단타 멀티 에이전트 시스템

Bybit 현물·USDT 무기한 선물용 멀티 에이전트 시스템입니다. 기획안 「암호화폐 단타 에이전트 시스템 기획안」(2026-12-18)을 바탕으로 만들었습니다.

> **법적 주의**: Bybit은 국내 FIU에 신고하지 않은 해외 거래소입니다. 실제 자금을 넣기 전에 기획안의 법규 섹션을 검토하고 전문가 자문을 받으세요. 이 코드는 법률·투자 자문이 아닙니다.

## 구조 (하위 에이전트 → 총괄 → 리스크 게이트 → 실행 엔진)

```
src/scalp_agent/
  config.py              리스크 한도·유니버스·수수료 설정 로더 (불변 객체)
  models.py              표준 양식: AgentReport, TradePlan, RiskDecision, AccountState
  data/
    bybit_public.py      Bybit V5 공개 API (캔들, 펀딩비, OI, 종목 정보, 시세 요약)
    downloader.py        백테스트용 과거 데이터 수집, 상장폐지 목록 기록
    store.py             Parquet 저장소 (나중에 TimescaleDB로 교체 가능)
    universe.py          종목 유니버스 규칙 (거래대금 상위 25, 스프레드, 상장 30일, 펀딩비 극단 제외)
  backtest/
    engine.py            봉 단위 엔진: 다음 봉 시가 체결, 손절 우선, 갭, 펀딩비, MAE 기반 청산
    strategies/          변동성 돌파, 추세 추종, 장중 모멘텀, 급등락 후 패턴, 평균회귀(대조군)
    walkforward.py       학습 12개월 / 검증 3개월 워크포워드, 통과 기준 판정
    stats.py             샤프, Deflated Sharpe Ratio, 몬테카를로 낙폭
    runner.py            전략 × 레버리지(1·3·5) × 비용(테이커·메이커) 전체 실행, 보고서 생성
  risk/
    gate.py              리스크 게이트: 코드로 정한 한도를 넘는 매매안은 무조건 거부
    sizing.py            손절폭 기준 포지션 크기, 격리 청산가
  agents/
    reporters.py         시장 데이터·파생시장·차트 에이전트 (코드)
    commander.py         총괄 책임자 (Claude API, 구조화 출력)
    registry.py          백테스트 통계 레지스트리 (예상 수익률은 여기서만 나옴)
    approval.py          사람 승인 게이트 (콘솔 / 드라이런, 텔레그램은 예정)
    orchestrator.py      한 주기 실행 + 계좌 손익 추적
  execution/engine.py    분할 지정가 진입 + 서버 손절 동시 등록, 익절 배치, 자기체결 방지, 주문 빈도 상한
  exchange/              거래소 추상화 (Bybit pybit 어댑터, 모의 거래소)
  monitor/               킬스위치, 감시층 (청산가 거리, 손절 없는 포지션, 손실 한도)
config/risk.yaml         리스크 한도 (사람만 수정, LLM은 바꿀 수 없음)
```

## 설계 원칙

- **LLM은 주문 권한이 없다.** 총괄(Claude)은 매매안 초안만 내고, 리스크 게이트(코드)가 검사하며, 실행 엔진만 주문합니다. API 키는 환경변수로만 읽고 LLM에 주지 않습니다.
- **근거 2개 규칙은 코드가 강제한다.** 서로 다른 종류의 보고서 2개 이상이 같은 방향이고, 검증된 전략 신호가 있을 때만 총괄을 호출합니다. 조건이 안 되면 LLM 호출 자체를 생략해 비용을 아낍니다.
- **예상 수익률은 백테스트에서만 나온다.** 총괄이 적은 값이 아니라 레지스트리의 워크포워드 검증 통계를 코드가 채웁니다. 통과 기준을 넘긴 전략만 쓸 수 있습니다.
- **손절은 거래소 서버에 있다.** 진입 주문에 `stopLoss`를 함께 넣어, 봇이 멈춰도 손절이 작동합니다.
- **포지션 크기는 손절폭으로 정한다.** 기본 1회 손실은 계좌의 0.75%이고 한도는 1%입니다. 한도의 90% 이상인 매매안은 사람이 승인해야 합니다.

## 사용법

```bash
uv venv --python 3.12 .venv && uv pip install -e ".[dev,llm]"     # 실거래 어댑터까지: ".[dev,llm,live]"
.venv/bin/python -m pytest -q
```

```bash
# 0단계: 데이터 수집 (BTC·ETH·SOL·XRP·DOGE + 기간 거래대금 상위 알트 5개)
.venv/bin/scalp-agent download --start 2024-01-01 --end 2026-11-30 --pick-alts
# 1단계: 백테스트 (results/<run_id>/summary.csv, report.md, registry.json)
.venv/bin/scalp-agent backtest
# Bybit 접속이 막힌 환경: Binance 공개 덤프로 예비 백테스트 (실전 레지스트리에서 제외됨)
.venv/bin/scalp-agent download-binance && .venv/bin/scalp-agent backtest --exchange binance
# 엣지 탐색 (일 단위 포트폴리오 후보 + 긴 봉 추세) 과 펀딩 캐리 확인 검증
.venv/bin/python scripts/edge_search.py && .venv/bin/python scripts/carry_confirm.py
.venv/bin/python scripts/edge_search2.py   # 2차 엣지 탐색
.venv/bin/python scripts/long_backtest.py   # 장기 재검증 (2021~)
# 현재 유니버스 확인
.venv/bin/scalp-agent universe
# 드라이런 한 주기 (모의 거래소, 실행 안 함; 총괄 호출에는 ANTHROPIC_API_KEY 또는 `ant auth login` 필요)
.venv/bin/scalp-agent cycle --symbols BTCUSDT ETHUSDT
```

## 로드맵 진행 상황

| 단계 | 상태 |
|---|---|
| 0. 기반 (데이터 수집·저장) | 수집기·저장소 완료. 24시간 수집 데몬, TimescaleDB, 대시보드는 아직 |
| 1. 연구·백테스트 | 엔진·전략 5개·워크포워드·DSR·MC 완료. Binance 데이터 예비 결과: 5개 전략 모두 탈락 ([docs/preliminary_backtest_binance](docs/preliminary_backtest_binance/README.md)). Bybit 데이터 실행 대기. 연구 에이전트(오픈소스·학술·뉴스, LLM)는 아직 |
| 2-a. 비용 절감 | 현실적 지정가 체결 시뮬레이션(역선택 반영) 완료. 결론: 비용 절감만으로는 다섯 전략 모두 플러스 불가 ([실험](docs/preliminary_backtest_binance/README.md#비용-절감-실험-2단계-착수)) |
| 2-b. 엣지 탐색 | 일 단위 포트폴리오(시계열·횡단면 모멘텀, 펀딩 캐리, 펀딩비 차익)와 긴 봉 추세 6개 후보, 총 270회 시도: 통과 0. 펀딩 캐리는 새 종목 확인 검증에서 재현 실패 ([결과](docs/edge_search_binance/README.md)) |
| 2-c. 2차 엣지 탐색 | 큰 한 방·적은 거래·펀딩비 방향 4개 후보 (채널 돌파, 변동성 스퀴즈, 펀딩 쏠림 역행, 급등락 롱 전용): 통과 0, 누적 시도 435회. 공통 패턴은 2024 강세장에서만 통함 ([결과](docs/edge_search2_binance/README.md)) |
| 2-d. 장기 재검증 | 2021년 초 대형 코인 25개(상장폐지 포함), 검증 2021-01~2026-11. 15개 전략군 모두 기준 미달. 1시간봉 단타는 6년 내내 매년 손실. 펀딩비 차익만 안정적(6년 중 4년 플러스, 최대 낙폭 2%, 연 약 4%) ([결과](docs/long_backtest_binance/README.md)) |
| 2. 총괄·리스크·실행 | 총괄·리스크 게이트·실행 엔진·킬스위치 1차 구현 (모의 거래소 테스트). 장애 시나리오 테스트, WebSocket 체결 처리는 아직 |
| 3. 테스트넷 | `BybitExchange(testnet=True)` 어댑터 있음, 실제 연결 검증 전. 텔레그램 승인은 아직 |

## 알려진 한계

- 백테스트 일별 수익률은 청산일 기준이라(보유 중 평가손익 미반영) 실제 낙폭이 더 클 수 있습니다.
- 지정가 체결은 1시간봉 고저가로 판정합니다(가격이 뚫고 지나가야 체결). 실제 호가 대기열·부분 체결은 반영하지 않습니다.
- 레버리지별 청산은 봉 안의 최대 역행폭으로 판정하는 근사치입니다.
- 백테스트 알트 선정은 기간 전체 거래대금 기준이라 사후 정보가 섞입니다.
