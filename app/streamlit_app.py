"""Streamlit 웹 (연우). 시나리오 선택 -> 주별 비중 입력 -> 결과 피드백.

실행 (저장소 루트에서):  streamlit run app/streamlit_app.py
규약: docs/INTERFACE.md · 연결층: app/services.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from app import charts, services  # noqa: E402

st.set_page_config(page_title="MarketSense AI", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 1240px; }
.ms-kicker { font-size: .78rem; letter-spacing: .05em; color: #666; margin-bottom: .1rem; }
.ms-big { font-size: 2rem; font-weight: 700; line-height: 1.15; }
.ms-step { display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.8rem; margin-right:.3rem;
           border:1px solid rgba(128,128,128,.35); color:#666; }
.ms-step.on { background:#257de0; border-color:#257de0; color:#fff; }
.ms-swatch { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:middle; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 캐시
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="데이터 준비 중…")
def market() -> services.MarketData:
    return services.load_market()


@st.cache_data(show_spinner=False)
def scenario_list() -> list[services.Scenario]:
    return services.scenarios(market())


@st.cache_data(show_spinner="국면 학습 중 (첫 주 결정일까지의 데이터만)…")
def regimes(cutoff: str, k: int):
    m = market()
    reg, labels = services.regimes_for(m, cutoff, k)
    return reg, labels, services.regime_order(m, reg, cutoff)


def reset(stage: str = "select") -> None:
    st.session_state.stage = stage
    if stage == "select":
        for key in ("sc", "week_w", "k"):
            st.session_state.pop(key, None)


def steps(active: int) -> None:
    names = ["① 시나리오 선택", "② 주별 비중 입력", "③ 결과"]
    st.markdown("".join(f"<span class='ms-step{' on' if i == active else ''}'>{n}</span>" for i, n in enumerate(names)),
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# ① 시나리오 선택
# ---------------------------------------------------------------------------
def page_select() -> None:
    m = market()
    steps(0)
    st.markdown("### 어떤 구간을 운용해 볼까요?")
    scs = scenario_list()
    eps = [s for s in scs if s.kind == "episode"]
    rolls = [s for s in scs if s.kind == "rolling"]

    kind = st.segmented_control("시나리오 종류", ["에피소드", "롤링 구간"], default="에피소드", key="kind")
    if kind == "롤링 구간":
        st.caption(f"{config.ROLLING_WINDOW_DAYS}거래일씩 겹치지 않게 자른 구간입니다.")
        if not rolls:
            st.info("롤링 구간이 없습니다.")
            return
        idx = st.select_slider("시작 시점", options=list(range(len(rolls))), value=len(rolls) - 1,
                               format_func=lambda i: rolls[i].start, key="roll_idx")
        sc = rolls[idx]
    else:
        st.caption(f"KOSPI 가 고점 대비 {abs(config.EPISODE_DD_THRESHOLD):.0%} 이상 빠진 구간입니다.")
        if not eps:
            st.info("에피소드가 없습니다.")
            return
        default = next((i for i, s in enumerate(eps) if s.key.startswith("2008")), len(eps) - 1)
        sc = st.radio("에피소드", eps, format_func=lambda s: s.title, key="ep_pick", index=default)

    n_weeks = len(services.weeks(m, sc))
    c1, c2, c3 = st.columns(3)
    c1.metric("기간", f"{sc.start} ~", sc.end, delta_color="off", delta_arrow="off", border=True)
    c2.metric("입력할 주", f"{n_weeks}주", border=True)
    k = c3.selectbox("국면 개수 (K-Means k)", list(range(config.K_RANGE[0], config.K_RANGE[1] + 1)), key="k_pick")

    close = m.kospi.set_index("date")["close"]
    st.plotly_chart(charts.scenario_preview(close, sc.start, sc.end), width="stretch", theme=None,
                    config={"displayModeBar": False})
    st.caption("시작일 이후의 움직임은 결과 화면에서 공개합니다.")

    if st.button("이 구간으로 시작", type="primary", key="start"):
        st.session_state.sc = sc
        st.session_state.k = k
        st.session_state.week_w = []
        st.session_state.stage = "input"
        st.rerun()


# ---------------------------------------------------------------------------
# ② 주별 비중 입력
# ---------------------------------------------------------------------------
def page_input() -> None:
    m = market()
    sc: services.Scenario = st.session_state.sc
    ws = services.weeks(m, sc)
    week_w: list[float] = st.session_state.week_w
    if len(week_w) >= len(ws):
        st.session_state.stage = "result"
        st.rerun()
    reg, labels, order = regimes(services.train_cutoff(m, sc), st.session_state.k)
    wk = ws[len(week_w)]
    info = services.week_info(m, reg, labels, wk)

    steps(1)
    top = st.columns([4, 1])
    with top[0]:
        st.markdown(f"<div class='ms-kicker'>{sc.title}</div>"
                    f"<div class='ms-big'>{wk.no}주차 / {len(ws)}주</div>", unsafe_allow_html=True)
        st.caption(f"이번 주 {wk.first_day} ~ {wk.last_day} · {wk.decision_day} 종가까지의 정보로 결정")
    with top[1]:
        if st.button("처음으로", key="to_select"):
            reset()
            st.rerun()
    st.progress(len(week_w) / len(ws))

    left, right = st.columns([3, 2], gap="large")
    with left:
        k = m.kospi.set_index("date")["close"]
        hist = k[k.index <= wk.decision_day].iloc[-130:]
        r = reg.set_index("date")["regime"]
        st.plotly_chart(charts.market_context(hist, r, labels, order), width="stretch", theme=None,
                        key=f"ctx_{wk.no}", config={"displayModeBar": False})
        if week_w:
            res = services.simulate(m, services.Scenario(sc.key, sc.kind, sc.start, ws[len(week_w) - 1].last_day), week_w)
            st.plotly_chart(charts.portfolio_vs_stock(res["sim"], height=260), width="stretch", theme=None,
                            key=f"sofar_{wk.no}", config={"displayModeBar": False})

    with right:
        color = charts.regime_colors(order).get(info.regime, charts.GRID)
        st.markdown(f"**현재 국면** &nbsp;<span class='ms-swatch' style='background:{color}'></span>{info.regime_label}",
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("변동성 (20일, 연율)", charts.fmt_pct(info.vol_20), border=True)
        b.metric("낙폭 (60일 고점 대비)", charts.fmt_pct(info.dd_60), border=True)
        a.metric("20일 수익률", charts.fmt_pct(info.ret_20, signed=True), border=True)
        b.metric("기준 비중 (EWMA)", charts.fmt_pct(info.baseline_w),
                 help=f"min(1, 목표 변동성 {config.TARGET_VOL:.0%} ÷ EWMA 변동성)", border=True)

        prev = int(round((week_w[-1] if week_w else 1.0) * 100))
        w = st.slider("이번 주 주식 비중", 0, 100, prev, 5, format="%d%%", key=f"w_{wk.no}")
        st.caption(f"주식 {w}% · 현금 {100 - w}% (현금 수익률 {config.RF_DAILY:.0%})")
        c1, c2 = st.columns(2)
        if c1.button("다음 주로", type="primary", width="stretch", key=f"next_{wk.no}"):
            week_w.append(w / 100)
            st.rerun()
        if c2.button("이전 주 다시", width="stretch", disabled=not week_w, key=f"back_{wk.no}"):
            week_w.pop()
            st.rerun()
        if st.button(f"남은 {len(ws) - len(week_w)}주를 {w}%로 채우고 결과 보기", width="stretch", key=f"fill_{wk.no}"):
            week_w.extend([w / 100] * (len(ws) - len(week_w)))
            st.session_state.stage = "result"
            st.rerun()

    if week_w:
        with st.expander(f"입력한 비중 ({len(week_w)}주)"):
            st.dataframe(pd.DataFrame({"주차": range(1, len(week_w) + 1),
                                       "기간": [f"{x.first_day} ~ {x.last_day}" for x in ws[:len(week_w)]],
                                       "주식 비중": [f"{v:.0%}" for v in week_w]}), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# ③ 결과
# ---------------------------------------------------------------------------
def page_result() -> None:
    m = market()
    sc: services.Scenario = st.session_state.sc
    week_w = st.session_state.week_w
    res = services.simulate(m, sc, week_w)
    fb, sim = res["feedback"], res["sim"]

    steps(2)
    st.markdown(f"<div class='ms-kicker'>결과</div><div class='ms-big'>{sc.title}</div>", unsafe_allow_html=True)
    st.markdown("")
    stock_total = sim["stock_value"].iloc[-1] / sim["stock_value"].iloc[0] - 1
    vs_s, vs_b = fb["vs_stock100"], fb["vs_baseline"]
    c = st.columns(4)
    c[0].metric("누적수익률", charts.fmt_pct(fb["total_return"], True),
                f"{vs_s['return_diff'] * 100:+.1f}%p vs 주식 100%", border=True)
    c[1].metric("MDD", charts.fmt_pct(fb["mdd"]), f"{vs_s['mdd_diff'] * 100:+.1f}%p vs 주식 100%",
                help="+ 이면 주식 100%보다 낙폭이 얕음", border=True)
    c[2].metric("일관성 점수", f"{fb['consistency']:.2f}",
                help=f"1 − |포트폴리오 변동성 − 목표 {config.TARGET_VOL:.0%}| ÷ 목표 (0~1)", border=True)
    c[3].metric("기준 비중 대비", f"{vs_b['return_diff'] * 100:+.1f}%p",
                f"MDD {vs_b['mdd_diff'] * 100:+.1f}%p · 주식 100% {charts.fmt_pct(stock_total, True)}",
                delta_color="off", delta_arrow="off", border=True)

    show_base = st.toggle("기준 비중(EWMA) 곡선도 보기", value=False, key="show_base")
    st.plotly_chart(charts.portfolio_vs_stock(sim, res["baseline_sim"] if show_base else None), width="stretch",
                    theme=None, key="res_curve")
    a, b = st.columns(2)
    with a:
        bw = res["baseline_w"].to_numpy()
        dates = res["sim"]["date"].astype(str).to_numpy()
        base_week = [float(bw[(dates >= w.first_day) & (dates <= w.last_day)].mean()) for w in res["weeks"]]
        wk_df = pd.DataFrame({"주차": [w.no for w in res["weeks"]], "내 비중": week_w, "기준 비중": base_week})
        st.plotly_chart(charts.weekly_weights(wk_df), width="stretch", theme=None, key="res_w")
    with b:
        st.plotly_chart(charts.drawdown(sim), width="stretch", theme=None, key="res_dd")

    out = sim.assign(weight=res["weights"].to_numpy(), baseline_w=res["baseline_w"].to_numpy())
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("결과 CSV", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"marketsense_{sc.start}_{sc.end}.csv", mime="text/csv", width="stretch")
    if d2.button("다른 시나리오", type="primary", width="stretch", key="again"):
        reset()
        st.rerun()


# ---------------------------------------------------------------------------
st.title("MarketSense AI")
m = market()
if m.source == "dummy":
    st.warning("**더미 데이터**로 보고 있습니다 (실제 KOSPI 아님). `data/processed/kospi_daily.csv` 가 생기면 자동으로 그 데이터를 씁니다.",
               icon="⚠️")
st.session_state.setdefault("stage", "select")
{"select": page_select, "input": page_input, "result": page_result}[st.session_state.stage]()

if services.USED_FALLBACK:
    st.caption("임시 구현으로 실행 중: " + ", ".join(f"`{x}`" for x in sorted(services.USED_FALLBACK))
               + " — src 구현이 들어오면 자동으로 바뀝니다.")
