"""설정 로더. 리스크 한도는 불변(frozen) 객체로 읽어 런타임 변경을 막는다."""

from __future__ import annotations

import fnmatch
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class HumanApproval(_Frozen):
    always: bool = True
    leverage_above: float = 3.0
    risk_near_limit_ratio: float = 0.9


class RiskLimits(_Frozen):
    max_risk_per_trade_pct: float = 1.0
    target_risk_per_trade_pct: float = 0.75
    max_effective_leverage: float = 3.0
    margin_mode: str = "isolated"
    min_liq_to_stop_ratio: float = 2.0
    require_server_stop: bool = True
    max_concurrent_positions: int = 3
    max_correlated_risk_pct: float = 2.0
    max_funding_to_expected_ratio: float = 0.30
    daily_loss_limit_pct: float = -3.0
    weekly_loss_limit_pct: float = -8.0
    monthly_loss_limit_pct: float = -15.0
    cumulative_loss_limit_pct: float = -30.0
    max_consecutive_losses: int = 4
    consecutive_loss_pause_hours: float = 12
    max_data_latency_sec: float = 2.0
    max_api_error_rate: float = 0.05
    maintenance_margin_rate: float = 0.005
    capital_cap_krw: float = 5_000_000
    human_approval: HumanApproval = Field(default_factory=HumanApproval)
    correlation_groups: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: {"crypto_beta": ("*",)}
    )

    def group_of(self, symbol: str) -> str:
        for name, patterns in self.correlation_groups.items():
            if any(fnmatch.fnmatch(symbol, p) for p in patterns):
                return name
        return symbol


class UniverseRules(_Frozen):
    top_n_by_turnover: int = 25
    min_turnover_24h_usdt: float = 50_000_000
    max_spread_pct: float = 0.05
    min_listing_age_days: int = 30
    max_abs_funding_8h_pct: float = 0.1
    stablecoins: tuple[str, ...] = ("USDT", "USDC", "DAI", "FDUSD", "USDE")


class FeeTable(_Frozen):
    spot: dict[str, float]
    linear: dict[str, float]
    slippage: dict[str, float]

    def slip(self, symbol: str) -> float:
        return self.slippage.get(symbol, self.slippage.get("default", 0.0005))


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_risk_limits() -> RiskLimits:
    return RiskLimits(**_load("risk.yaml"))


def load_universe_rules() -> UniverseRules:
    return UniverseRules(**_load("universe.yaml"))


def load_fees() -> FeeTable:
    return FeeTable(**_load("fees.yaml"))
