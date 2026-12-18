"""백테스트 산출물 차트: 검증 구간 자산곡선, 월별 수익률 (정적 PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 검증된 기본 범주형 팔레트 (밝은 배경), 고정 순서
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
POS, NEG = "#257de0", "#ec4647"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style():
    for name in ("NanumGothic", "NanumSquareRound", "Noto Sans CJK KR"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.unicode_minus": False, "axes.axisbelow": True, "figure.dpi": 100,
    })


def plot_equity(daily: dict[str, dict[str, pd.Series]], out: Path, title: str) -> Path:
    """daily[scenario][strategy] = 일별 수익률. 시나리오별 패널(같은 y축)."""
    _style()
    scen = list(daily)
    strategies = sorted({s for d in daily.values() for s in d})
    color = {s: SERIES[i % len(SERIES)] for i, s in enumerate(strategies)}
    fig, axes = plt.subplots(1, len(scen), figsize=(8 * len(scen), 4.8), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scen, strict=True):
        ends = []
        for s in strategies:
            if s not in daily[sc]:
                continue
            eq = (1 + daily[sc][s]).cumprod()
            ax.plot(eq.index, eq.values, color=color[s], lw=2, label=s)
            ends.append([eq.values[-1], s])
        ax.axhline(1.0, color=TEXT2, lw=1, ls=(0, (4, 3)))
        # 끝점 직접 라벨 (겹치지 않게 최소 간격 확보)
        ends.sort()
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.045
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        x_end = max(daily[sc][s].index[-1] for s in daily[sc])
        for y, s in ends:
            ax.annotate(s, (x_end, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TEXT)
        ax.set_title(f"비용: {sc}", loc="left", color=TEXT, fontsize=11)
        ax.set_ylabel("자본 배수 (시작 = 1.0)")
        ax.margins(x=0.02)
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.tight_layout(rect=(0, 0, 0.93, 0.95))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def plot_monthly(daily: dict[str, pd.Series], out: Path, title: str) -> Path:
    """전략별 월 수익률 소형 다중 차트 (같은 y축). 양수 파랑, 음수 빨강."""
    _style()
    strategies = sorted(daily)
    fig, axes = plt.subplots(len(strategies), 1, figsize=(10, 1.9 * len(strategies) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, s in zip(axes[:, 0], strategies, strict=True):
        d = daily[s]
        m = (1 + d).groupby(d.index.tz_localize(None).to_period("M")).prod() - 1
        x = m.index.to_timestamp()
        ax.bar(x, m.values * 100, width=22, color=[POS if v >= 0 else NEG for v in m.values],
               edgecolor="white", linewidth=1)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.axhline(30, color=TEXT2, lw=0.8, ls=(0, (2, 3)))
        ax.set_title(f"{s}  (월 평균 {m.mean() * 100:+.1f}%, 30% 달성 {int((m >= 0.3).sum())}/{len(m)}개월)",
                     loc="left", color=TEXT, fontsize=10)
        ax.set_ylabel("%")
    axes[0, 0].annotate("점선 = 월 30% 목표", xy=(1, 1), xycoords="axes fraction", ha="right", va="bottom",
                        fontsize=8, color=TEXT2)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out
