"""Plotly 차트 (연우).

색 규칙: 내 포트폴리오 = 기본 잉크(가장 진한 선), 주식 100% = 노랑, 기준(baseline) = 파랑.
국면 배경은 변동성 순서대로 한 색(파랑)의 밝기 단계 — 상태색을 쓰지 않는다. 이중 y축은 쓰지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

FONT = 'system-ui, -apple-system, "Segoe UI", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR", sans-serif'
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
USER = INK
STOCK = "#f2a600"
BASE = "#257de0"
# 낮은 변동성 → 높은 변동성 (같은 파랑 램프의 단계)
REGIME_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be"]


def _layout(fig: go.Figure, height: int, ytitle: str | None = None, yfmt: str | None = None,
            legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=72, r=60, t=28, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK2), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, showspikes=True,
                     spikemode="across", spikethickness=1, spikecolor=AXIS, spikedash="solid")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, automargin=True,
                     title=dict(text=ytitle, standoff=8))
    fig.update_xaxes(automargin=True)
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def regime_colors(order: list[int]) -> dict[int, str]:
    """order = 변동성 오름차순 국면 번호."""
    ramp = REGIME_RAMP if len(order) >= 4 else [REGIME_RAMP[0], REGIME_RAMP[1], REGIME_RAMP[3]][: len(order)]
    return {r: ramp[i] for i, r in enumerate(order)}


def _regime_spans(reg: pd.Series) -> list[tuple[str, str, int]]:
    """연속된 같은 국면을 (시작, 끝, 국면) 구간으로."""
    spans = []
    if reg.empty:
        return spans
    cur, s, prev = reg.iloc[0], reg.index[0], reg.index[0]
    for d, r in reg.iloc[1:].items():
        if r != cur:
            spans.append((s, d, int(cur)))
            cur, s = r, d
        prev = d
    spans.append((s, prev, int(cur)))
    return spans


def market_context(close: pd.Series, reg: pd.Series, labels: dict, order: list[int], height: int = 340) -> go.Figure:
    """결정일까지의 KOSPI 와 국면 배경. close/reg index = date 문자열."""
    colors = regime_colors(order)
    fig = go.Figure()
    x = pd.to_datetime(close.index)
    fig.add_trace(go.Scatter(x=x, y=close.values, mode="lines", name="KOSPI", line=dict(color=INK, width=2),
                             hovertemplate="%{y:,.0f}"))
    r = reg.reindex(close.index).dropna().astype(int)
    for s, e, k in _regime_spans(r):
        fig.add_vrect(x0=pd.Timestamp(s), x1=pd.Timestamp(e), fillcolor=colors.get(k, GRID), opacity=0.35,
                      line_width=0, layer="below")
    for k in order:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=labels.get(str(k), f"국면 {k}"),
                                 marker=dict(symbol="square", size=12, color=colors[k], opacity=0.6), hoverinfo="skip"))
    _layout(fig, height, "KOSPI")
    fig.update_xaxes(type="date")
    return fig


def portfolio_vs_stock(sim: pd.DataFrame, baseline: pd.DataFrame | None = None, height: int = 400) -> go.Figure:
    """내 포트폴리오 vs 주식 100% (누적수익률). sim: run_simulation 반환."""
    x = pd.to_datetime(sim["date"])
    series = [("주식 100%", sim["stock_value"], STOCK, 2)]
    if baseline is not None:
        series.append(("기준 비중 (EWMA)", baseline["port_value"], BASE, 2))
    series.append(("내 포트폴리오", sim["port_value"], USER, 3))
    fig = go.Figure()
    for name, v, c, w in series:
        cum = v / v.iloc[0] - 1
        fig.add_trace(go.Scatter(x=x, y=cum, mode="lines", name=name, line=dict(color=c, width=w),
                                 hovertemplate="%{y:+.1%}"))
        fig.add_annotation(x=x.iloc[-1], y=cum.iloc[-1], text=f"{cum.iloc[-1]:+.1%}", showarrow=False,
                           xanchor="left", xshift=6, font=dict(color=INK, size=12))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    _layout(fig, height, "누적수익률", ".0%")
    return fig


def weekly_weights(week_df: pd.DataFrame, height: int = 260) -> go.Figure:
    """week_df: 주차, 내 비중, 기준 비중"""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=week_df["주차"], y=week_df["내 비중"], name="내 비중",
                         marker=dict(color=USER, cornerradius=4, line=dict(width=0)), width=0.5,
                         hovertemplate="%{y:.0%}"))
    fig.add_trace(go.Scatter(x=week_df["주차"], y=week_df["기준 비중"], name="기준 비중 (EWMA)", mode="lines",
                             line=dict(color=BASE, width=2, shape="hv"), hovertemplate="%{y:.0%}"))
    _layout(fig, height, "주식 비중", ".0%")
    fig.update_yaxes(range=[0, 1.05])
    fig.update_xaxes(title=dict(text="주차", standoff=6), showspikes=False, dtick=max(1, len(week_df) // 12))
    return fig


def drawdown(sim: pd.DataFrame, height: int = 220) -> go.Figure:
    x = pd.to_datetime(sim["date"])
    fig = go.Figure()
    sdd = sim["stock_value"] / sim["stock_value"].cummax() - 1
    fig.add_trace(go.Scatter(x=x, y=sdd, mode="lines", name="주식 100%", line=dict(color=STOCK, width=2),
                             hovertemplate="%{y:.1%}"))
    fig.add_trace(go.Scatter(x=x, y=sim["mdd_running"], mode="lines", name="내 포트폴리오",
                             line=dict(color=USER, width=2), hovertemplate="%{y:.1%}"))
    _layout(fig, height, "고점 대비 낙폭", ".0%")
    return fig


def scenario_preview(close: pd.Series, start: str, end: str, height: int = 260) -> go.Figure:
    """시작일까지의 KOSPI 만 보여 주고 시나리오 구간은 빈 칸으로 표시 (결과를 미리 보지 않게)."""
    before = close[close.index < start]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pd.to_datetime(before.index), y=before.values, mode="lines", name="KOSPI",
                             line=dict(color=INK, width=2), hovertemplate="%{y:,.0f}"))
    fig.add_vrect(x0=pd.Timestamp(start), x1=pd.Timestamp(end), fillcolor=BASE, opacity=0.10, line_width=0,
                  annotation_text="시나리오 구간", annotation_position="top left",
                  annotation_font=dict(color=INK2, size=12))
    _layout(fig, height, "KOSPI", legend=False)
    fig.update_xaxes(type="date", range=[pd.Timestamp(start) - pd.DateOffset(years=3), pd.Timestamp(end)])
    fig.update_yaxes(type="log")
    return fig


def fmt_pct(x: float, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:+.1%}" if signed else f"{x:.1%}"
