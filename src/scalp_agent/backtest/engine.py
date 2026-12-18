"""이벤트 기반 봉 단위 백테스트 엔진.

규칙 (기획안 '비용·체결 가정'):
- 봉이 마감된 뒤 신호를 내고, 다음 봉 시가에 체결 (미래 정보 차단)
- 한 봉 안에서 손절과 익절이 모두 닿으면 손절이 먼저라고 본다 (보수적)
- 갭으로 손절가를 넘어 시작하면 시가에 체결
- 펀딩비: 펀딩 시각에 포지션을 들고 있으면 실제 이력대로 정산
- 레버리지별 청산: 봉 안의 최대 역행폭(MAE)으로 판정 -> 레버리지마다 엔진을 다시 돌릴 필요 없음
- 수수료·슬리피지는 체결 종류(시장가/지정가)를 기록해 두고 비용 시나리오별로 사후 적용

실전 실행 엔진과 같은 전략 모듈(strategies/*)의 신호를 그대로 쓴다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Signals:
    """길이 n 배열. 봉 i 마감 시점에 내린 결정 (체결은 i+1 시가)."""

    n: int
    side: np.ndarray = field(init=False)        # +1 롱, -1 숏, 0 없음
    stop_dist: np.ndarray = field(init=False)   # 체결가 대비 손절 거리 (가격 단위)
    tp_dist: np.ndarray = field(init=False)     # 익절 거리 (nan = 없음)
    trail_dist: np.ndarray = field(init=False)  # 추적 손절 거리 (nan = 없음)
    exit_at: np.ndarray = field(init=False)     # 이 봉 시가에 시간 청산 (-1 = 없음)
    exit_long: np.ndarray = field(init=False)   # 봉 마감에 롱 청산 신호 -> 다음 시가 청산
    exit_short: np.ndarray = field(init=False)

    def __post_init__(self):
        n = self.n
        self.side = np.zeros(n, dtype=np.int8)
        self.stop_dist = np.full(n, np.nan)
        self.tp_dist = np.full(n, np.nan)
        self.trail_dist = np.full(n, np.nan)
        self.exit_at = np.full(n, -1, dtype=np.int64)
        self.exit_long = np.zeros(n, dtype=bool)
        self.exit_short = np.zeros(n, dtype=bool)


TRADE_COLS = [
    "symbol", "strategy", "side", "entry_time", "exit_time", "entry_price", "exit_price",
    "reason", "exit_kind", "gross_ret", "funding_ret", "mae", "bars",
]


def run_signals(bars: pd.DataFrame, sig: Signals, symbol: str = "", strategy: str = "") -> pd.DataFrame:
    """한 종목에 신호를 적용해 거래 목록을 만든다. 종목당 동시에 포지션 1개."""
    # 파이썬 리스트 인덱싱이 numpy 스칼라 접근보다 훨씬 빠르다
    o = bars["open"].to_numpy(float).tolist()
    h = bars["high"].to_numpy(float).tolist()
    lo = bars["low"].to_numpy(float).tolist()
    c = bars["close"].to_numpy(float).tolist()
    fr = (bars["funding_rate"].to_numpy(float) if "funding_rate" in bars else np.zeros(len(bars))).tolist()
    exit_long = sig.exit_long.tolist()
    exit_short = sig.exit_short.tolist()
    idx = bars.index
    n = len(bars)
    trades = []
    entry_candidates = np.flatnonzero(sig.side[:-1] != 0).tolist()
    k = 0
    next_free = 0
    while k < len(entry_candidates):
        i = entry_candidates[k]
        k += 1
        if i < next_free:
            continue
        j0 = i + 1
        s = int(sig.side[i])
        fill = o[j0]
        if not math.isfinite(fill) or fill <= 0:
            continue
        sd = float(sig.stop_dist[i])
        stop = fill - s * sd if math.isfinite(sd) and sd > 0 else math.nan
        tp = fill + s * float(sig.tp_dist[i]) if math.isfinite(sig.tp_dist[i]) else math.nan
        trail_d = float(sig.trail_dist[i])
        trail = math.nan
        t_exit = int(sig.exit_at[i])
        funding = 0.0
        mae = 0.0
        exit_px = math.nan
        reason = "end"
        kind = "market"
        j = j0
        pending = False
        while j < n:
            # 1) 봉 시작 시점 청산 (시간 청산 / 직전 봉 청산 신호)
            if j > j0 and (pending or (t_exit >= 0 and j >= t_exit)):
                exit_px, reason = o[j], ("signal" if pending else "time")
                break
            # 2) 펀딩 정산 (진입 봉의 펀딩 시각은 제외: 체결과 동시라 보유로 보지 않음)
            if j > j0 and fr[j] != 0.0:
                funding -= s * fr[j] * (o[j] / fill)
            # 3) 봉 안 역행/손절/익절
            eff_stop = stop
            if math.isfinite(trail):
                eff_stop = trail if not math.isfinite(eff_stop) else (max(eff_stop, trail) if s > 0 else min(eff_stop, trail))
            adverse = (fill - lo[j]) / fill if s > 0 else (h[j] - fill) / fill
            if math.isfinite(eff_stop):
                hit = lo[j] <= eff_stop if s > 0 else h[j] >= eff_stop
                if hit:
                    px = min(o[j], eff_stop) if s > 0 else max(o[j], eff_stop)
                    mae = max(mae, s * (fill - px) / fill)  # 손절가까지만 역행으로 본다
                    exit_px, reason = px, ("trail" if math.isfinite(trail) and eff_stop == trail else "stop")
                    break
            mae = max(mae, adverse)
            if math.isfinite(tp):
                hit_tp = h[j] >= tp if s > 0 else lo[j] <= tp
                if hit_tp:
                    exit_px = max(o[j], tp) if s > 0 else min(o[j], tp)
                    reason, kind = "tp", "limit"
                    break
            # 4) 봉 마감: 추적 손절 갱신, 청산 신호
            if math.isfinite(trail_d):
                cand = c[j] - s * trail_d
                trail = cand if not math.isfinite(trail) else (max(trail, cand) if s > 0 else min(trail, cand))
            if (s > 0 and exit_long[j]) or (s < 0 and exit_short[j]):
                pending = True
            j += 1
        if j >= n:
            j = n - 1
            exit_px, reason = c[j], "end"
        trades.append((symbol, strategy, s, j0, j, fill, exit_px, reason, kind,
                       s * (exit_px / fill - 1), funding, mae, j - j0 + 1))
        # 봉 안 청산(손절·익절)은 그 봉 마감 이후 신호부터, 시가 청산은 같은 시가에 재진입(반전) 허용
        next_free = j if reason in ("stop", "trail", "tp") else j - 1
    df = pd.DataFrame(trades, columns=TRADE_COLS)
    df["entry_time"] = idx[df["entry_time"].to_numpy(dtype=np.int64)] if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    df["exit_time"] = idx[df["exit_time"].to_numpy(dtype=np.int64)] if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    return df


@dataclass(frozen=True)
class CostModel:
    taker: float = 0.00055
    maker: float = 0.0002
    slippage: float = 0.0005
    maker_entries: bool = False  # True: 진입·익절을 지정가(메이커)로 가정한 시나리오
    mmr: float = 0.005


def apply_costs(trades: pd.DataFrame, cost: CostModel, leverage: float,
                slippage_by_symbol: dict[str, float] | None = None) -> pd.DataFrame:
    """비용과 레버리지를 반영해 거래당 순수익률(명목 대비, 자본 대비)을 계산한다."""
    t = trades.copy()
    if t.empty:
        for col in ("net_ret", "eq_ret", "liquidated"):
            t[col] = pd.Series(dtype=float)
        return t
    slip = t["symbol"].map(slippage_by_symbol or {}).fillna(cost.slippage).to_numpy()
    entry_fee = cost.maker if cost.maker_entries else cost.taker
    entry_slip = np.zeros(len(t)) if cost.maker_entries else slip
    is_limit_exit = (t["exit_kind"] == "limit").to_numpy()
    exit_fee = np.where(is_limit_exit & cost.maker_entries, cost.maker, cost.taker)
    exit_slip = np.where(is_limit_exit, 0.0, slip)
    t["net_ret"] = t["gross_ret"] - entry_fee - exit_fee - entry_slip - exit_slip + t["funding_ret"]
    liq_frac = 1 / leverage - cost.mmr
    t["liquidated"] = t["mae"] >= liq_frac
    t["eq_ret"] = np.where(t["liquidated"], -1.0, np.maximum(leverage * t["net_ret"], -1.0))
    return t
