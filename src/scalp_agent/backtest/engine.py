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
    "reason", "entry_kind", "exit_kind", "gross_ret", "funding_ret", "mae", "bars",
]


@dataclass(frozen=True)
class ExecConfig:
    """체결 방식.

    entry="limit": 신호 봉 종가 x (1 - side x entry_offset) 에 지정가(PostOnly)를 건다.
      다음 봉부터 entry_timeout 봉 안에 가격이 그 값을 **뚫고 지나가야** 체결(줄 서기 보수 가정),
      체결가는 지정가. 못 채우면 fallback="miss"(포기) 또는 "market"(시한 다음 봉 시가 시장가).
      -> 강하게 달아나는 좋은 신호일수록 놓치는 역선택이 자연스럽게 반영된다.
    exit="limit": 시간·신호 청산을 그 봉 시가 x (1 + side x exit_offset) 지정가로 건다.
      exit_timeout 봉 안에 못 채우면 시장가. 그동안 손절은 계속 작동한다.
    손절은 항상 시장가(테이커), 익절은 항상 지정가.
    """

    entry: str = "market"
    entry_offset: float = 0.0
    entry_timeout: int = 1
    fallback: str = "miss"
    exit: str = "market"
    exit_offset: float = 0.0
    exit_timeout: int = 1

    @property
    def label(self) -> str:
        if self.entry == "market" and self.exit == "market":
            return "market"
        return (f"limit{self.entry_offset * 1e4:g}bp_t{self.entry_timeout}_{self.fallback}"
                f"_exit{self.exit}")


MARKET = ExecConfig()


def run_signals(bars: pd.DataFrame, sig: Signals, symbol: str = "", strategy: str = "",
                cfg: ExecConfig = MARKET) -> pd.DataFrame:
    """한 종목에 신호를 적용해 거래 목록을 만든다. 종목당 동시에 포지션 1개.

    반환 DataFrame 의 attrs["missed"] 에 지정가 미체결로 놓친 신호 수를 적는다.
    """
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
    missed = 0
    entry_candidates = np.flatnonzero(sig.side[:-1] != 0).tolist()
    limit_entry = cfg.entry == "limit"
    limit_exit = cfg.exit == "limit"
    next_free = 0
    for i in entry_candidates:
        if i < next_free:
            continue
        s = int(sig.side[i])
        t_exit = int(sig.exit_at[i])
        # ---- 진입 체결
        entry_kind = "market"
        if limit_entry:
            lim = c[i] * (1 - s * cfg.entry_offset)
            j0 = -1
            for jj in range(i + 1, min(i + 1 + cfg.entry_timeout, n)):
                if (s > 0 and lo[jj] < lim) or (s < 0 and h[jj] > lim):
                    j0 = jj
                    break
            if j0 >= 0:
                fill, entry_kind = lim, "limit"
            elif cfg.fallback == "market" and i + 1 + cfg.entry_timeout < n:
                j0 = i + 1 + cfg.entry_timeout
                fill = o[j0]
            else:
                missed += 1
                next_free = min(i + 1 + cfg.entry_timeout, n) - 1
                continue
        else:
            j0 = i + 1
            fill = o[j0]
        if not math.isfinite(fill) or fill <= 0 or (t_exit >= 0 and j0 >= t_exit):
            continue
        sd = float(sig.stop_dist[i])
        stop = fill - s * sd if math.isfinite(sd) and sd > 0 else math.nan
        tp = fill + s * float(sig.tp_dist[i]) if math.isfinite(sig.tp_dist[i]) else math.nan
        trail_d = float(sig.trail_dist[i])
        trail = math.nan
        funding = 0.0
        mae = 0.0
        exit_px = math.nan
        reason = "end"
        kind = "market"
        j = j0
        pending = False
        exiting = False      # 지정가 청산 대기 중
        exit_lim = math.nan
        exit_deadline = -1
        exit_reason = ""
        while j < n:
            # 1) 봉 시작 시점 청산 (시간 청산 / 직전 봉 청산 신호)
            if not exiting and j > j0 and (pending or (t_exit >= 0 and j >= t_exit)):
                exit_reason = "signal" if pending else "time"
                if not limit_exit:
                    exit_px, reason = o[j], exit_reason
                    break
                exiting = True
                exit_lim = o[j] * (1 + s * cfg.exit_offset)
                exit_deadline = j + cfg.exit_timeout
            if exiting and j >= exit_deadline:
                exit_px, reason = o[j], exit_reason  # 지정가 미체결 -> 시장가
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
            if exiting:
                if (s > 0 and h[j] > exit_lim) or (s < 0 and lo[j] < exit_lim):
                    exit_px, reason, kind = exit_lim, exit_reason, "limit"
                    break
                j += 1
                continue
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
            exit_px, reason, kind = c[j], "end", "market"
        trades.append((symbol, strategy, s, j0, j, fill, exit_px, reason, entry_kind, kind,
                       s * (exit_px / fill - 1), funding, mae, j - j0 + 1))
        # 봉 안 청산은 그 봉 마감 이후 신호부터, 시가 시장가 청산은 같은 시가에 재진입(반전) 허용
        intrabar = reason in ("stop", "trail", "tp") or kind == "limit"
        next_free = j if intrabar else j - 1
    df = pd.DataFrame(trades, columns=TRADE_COLS)
    df["entry_time"] = idx[df["entry_time"].to_numpy(dtype=np.int64)] if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    df["exit_time"] = idx[df["exit_time"].to_numpy(dtype=np.int64)] if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    df.attrs["missed"] = missed
    df.attrs["signals"] = len(entry_candidates)
    return df


@dataclass(frozen=True)
class CostModel:
    taker: float = 0.00055
    maker: float = 0.0002
    slippage: float = 0.0005
    maker_entries: bool = False  # True: 진입·익절을 모두 메이커로 가정한 낙관적 시나리오 (비교용)
    by_kind: bool = False        # True: 기록된 체결 종류대로 (지정가 = 메이커·슬리피지 0, 시장가 = 테이커+슬리피지)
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
    is_limit_exit = (t["exit_kind"] == "limit").to_numpy()
    if cost.by_kind:
        is_limit_entry = (t["entry_kind"] == "limit").to_numpy()
        entry_fee = np.where(is_limit_entry, cost.maker, cost.taker)
        entry_slip = np.where(is_limit_entry, 0.0, slip)
        exit_fee = np.where(is_limit_exit, cost.maker, cost.taker)
    else:
        entry_fee = cost.maker if cost.maker_entries else cost.taker
        entry_slip = np.zeros(len(t)) if cost.maker_entries else slip
        exit_fee = np.where(is_limit_exit & cost.maker_entries, cost.maker, cost.taker)
    exit_slip = np.where(is_limit_exit, 0.0, slip)
    t["net_ret"] = t["gross_ret"] - entry_fee - exit_fee - entry_slip - exit_slip + t["funding_ret"]
    liq_frac = 1 / leverage - cost.mmr
    t["liquidated"] = t["mae"] >= liq_frac
    t["eq_ret"] = np.where(t["liquidated"], -1.0, np.maximum(leverage * t["net_ret"], -1.0))
    return t
