# =====================================================================
# [3차] app.py – 마린시티 호안 월파 위험 예측 대시보드
#   파고·주기·여유고를 넣으면 2차에서 학습한 Random Forest 로 위험 등급과 등급별 확률을 보여 주고,
#   EurOtop 경사식 공식으로 월파량과 월파 모습(3D·2D)을 함께 보여 줍니다.
#   등급 기준은 국내 기준 KDS 64 10 10 : 2020 허용 월파량입니다.
#
# 실행 (step3_dashboard 폴더에서, 1차·2차를 먼저 실행):
#   py -m streamlit run app.py
#
# 화면 순서 (v32)
#   [머리줄] 팀 마크·제목 | 화면 선택(한눈에 보기 / 전문가용 상세) | AI·공식 일치 여부, 모델 정확도
#   [한눈에 보기 – 첫 화면, 스크롤 없이 보임]
#         왼쪽: 위험 등급 카드 → 입력(파고·주기·여유고, 시나리오 버튼) → 지금 파도 상황
#         오른쪽: 보기 선택 → 월파 모습(3D·2D, 브라우저 높이에 맞춰 늘고 줄어듦) → 핵심 수치 4개
#   [한눈에 보기 – 아래] 등급 게이지(AI·경험식) + 나머지 수치
#   [전문가용 상세] 월파량 · AI 검증 · 허용 월파량 · 계산 과정 · 그래프 · 파라미터 · 전제 조건
#
# 변경 이력
#   2026-10-28  최초 작성
#   2026-10-29  (v7) 흰 배경, 월파 모습을 위험 표시 위로, 입력은 파고·주기·여유고만 위에 두고 나머지는 아래로,
#               차바 당시 제방(기립식 차수벽 없음)
#   2026-10-29  (v8) 첫 화면에 입력·그림·위험이 함께 보이게: 그림 높이 460 px, 위험 등급 카드를 슬라이더 아래로
#   2026-10-29  (v9) 3D·2D 그림 품질 개선 (부드러운 바다, 사진 같은 물보라 기둥)
#   2026-10-29  (v10) 처오름이 바다 면과 이어지게 수정 (떠 있는 물 판 제거)
#   2026-10-31  (v11) 상단에 팀 이름(월파고)과 마크, 단면에 기초사석·피복석 채움, 틈에서 솟는 물보라 제거
#   2026-10-31  (v12) 호안 꼭대기 위험 등급 색을 진하게 (3D·2D)
#   2026-11-01  (v13) 2D 실시간 입자 시뮬레이션 추가 (컴퓨터 성능에 맞춰 입자 수 최대)
#   2026-11-03  (v14) '태풍 차바(2016) 당시 조건으로' 버튼 추가
#   2026-11-03  (v15) 버튼을 슬라이더 아래 작은 '차바' 버튼으로, 2D 시뮬레이션을 시제품 방식(규칙파)으로 되돌리고 해상도·속도 개선
#   2026-11-03  (v16) 2D 시뮬레이션: 호안을 넘으려는 순간 물이 사라지던 문제 수정
#   2026-11-21  (v17) 3D 를 '3D 풍경'과 '3D 수조' 두 가지로, 건물·도로 품질 개선, 화면 해상도 자동 조절
#   2026-11-21  (v18) 3D 물보라를 물기둥·물줄기 방식으로(벽처럼 보이지 않게), 바다 거품·TTP·기초사석 품질 개선
#   2026-11-21  (v19) 3D: 넘어오는 물 덩어리, 보행로·도로를 덮는 흰 물살, 물에 밀리는 차, 보행로 물 깊이 표시
#   2026-11-21  (v20) 'AI 검증' 칸 추가 (교수님 요청): 지금 입력에서 AI와 공식 비교, 전체 검증 결과, 틀리는 조건, 확률 신뢰도, 변수 중요도
#   2026-11-23  (v21) 'AI 검증' 칸을 단순하게: 핵심 세 가지 + TTA 신뢰성 요구사항 15개 자가점검, 나머지는 접어 둠
#   2026-11-26  (v30) '2D 그림' 보기 제거, AI 검증 ②를 macro-F1(시험 정확도)로, 학습 데이터 1만 건으로 다시 학습한 모델 사용
#   2026-11-26  (v31) 화면을 '한눈에 보기'(등급·3D·세 가지 요약)와 '전문가용 상세'(확률·월파량·AI 검증·계산) 두 탭으로 나눔, 3D 설명 상자 숨김
#   2026-11-30  (v32) 디자인 시안 A '해양 관제실': 어두운 테마, 제목·탭·상태를 머리줄 한 줄로 합침, 위험 등급을 왼쪽 카드로,
#               입력 이름을 짧게(설명은 ? 도움말로), 시나리오 버튼 3개(차바·평상시·극한), 3D 아래 핵심 수치 4개,
#               3D 높이를 브라우저 높이에 맞춤(노트북 1440×760 에서 스크롤 없이 입력·3D 가 모두 보임),
#               화면 선택을 탭 대신 버튼으로 바꿔 보이는 화면만 계산 (전문가 화면이 첫 화면을 느리게 하지 않음)
# =====================================================================
from __future__ import annotations

import json
import math
import re
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import overtopping as ot  # noqa: E402
import section2d  # noqa: E402
import section_sim  # noqa: E402
import threescene  # noqa: E402

# ---------------------------------------------------------------------
# 색 (v32: 어두운 '해양 관제실' 테마. 바탕·글자색은 .streamlit/config.toml 과 같게)
# ---------------------------------------------------------------------
GRADE_COLORS = ["#22C55E", "#F5A524", "#EF4444"]   # 어두운 바탕에서 잘 보이는 등급 색 (안전·주의·위험)
GRADE_SOFT = ["#163A28", "#3D2E0E", "#3A1418"]     # 등급 카드 바탕 (같은 색을 어둡게)
GRADE_TEXT = ["#86EFAC", "#FCD34D", "#FCA5A5"]     # 등급 카드 안 설명 글자
GRADE_MEANING = [
    "사람과 차량이 통행해도 되는 수준입니다.",
    "사람·차량 통행이 위험한 수준입니다. 보행로와 도로 통제가 필요합니다.",
    "배후 주거·상업 지역에 피해가 우려되는 수준입니다.",
]
BG, TEXT, MUTED, PANEL, LINE = "#0A111C", "#E6EDF5", "#8A9BB2", "#101A28", "#22324A"
ACCENT, GRID = "#38BDF8", "#1C2A3E"
VIEW_H = 540   # 월파 모습(3D·2D) 기본 높이 (픽셀). 실제 높이는 아래 CSS 가 브라우저 높이에 맞춤
VIEW_OFFSET = 166 # 브라우저 높이에서 3D 를 뺀 나머지(머리줄·보기 선택·핵심 수치·여백) 높이 (픽셀)

st.set_page_config(page_title="월파고 · 마린시티 호안 월파 위험 예측", page_icon="🌊", layout="wide")
st.markdown(
    f"""
<style>
header[data-testid="stHeader"] {{ display: none; }}            /* Streamlit 기본 상단 바 숨김 (자리 확보) */
.block-container, [data-testid="stMainBlockContainer"] {{ padding: 0 1.25rem .6rem 1.25rem; max-width: none; }}
div[data-testid="stVerticalBlock"] {{ gap: .75rem; }}
.mono {{ font-family: 'JetBrains Mono', 'Consolas', monospace; font-variant-numeric: tabular-nums; }}
/* 머리줄: 화면 전체 폭, 조금 다른 바탕 + 아래 선 (시안 A) */
.st-key-topbar {{ width: calc(100% + 2.5rem) !important; background: #0C1522; border-bottom: 1px solid {LINE}; margin: 0 -1.25rem .2rem -1.25rem; padding: .25rem 1.25rem; }}
.brand {{ display: flex; align-items: center; gap: 12px; height: 44px; }}
.brand .team {{ font-size: 1.3rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.3px; }}
.brand .bar {{ width: 1px; height: 22px; background: {LINE}; }}
.brand .t {{ font-size: .98rem; color: #C9D6E6; line-height: 1.25; }}
.brand .s {{ font-size: .74rem; color: {MUTED}; }}
.pills {{ display: flex; justify-content: flex-end; gap: 8px; align-items: center; height: 44px; flex-wrap: wrap; }}
.pill {{ display: flex; align-items: center; gap: 7px; font-size: .78rem; color: {MUTED}; border: 1px solid {LINE};
         border-radius: 999px; padding: 4px 11px; background: {PANEL}; white-space: nowrap; }}
.pill b {{ color: {TEXT}; }}
.dot {{ width: 7px; height: 7px; border-radius: 50%; }}
/* 화면 선택·보기 선택 버튼: 어두운 통 안에 선택된 칸만 밝게 (시안 A) */
.st-key-page [data-testid="stButtonGroup"], .st-key-viewbar [data-testid="stButtonGroup"] {{
    display: inline-flex; width: auto; background: #0B1420; border: 1px solid {LINE}; border-radius: 9px; padding: 3px; gap: 2px; }}
.st-key-page button, .st-key-viewbar button {{ border: none !important; background: transparent !important; color: {MUTED} !important;
    border-radius: 6px !important; min-height: 0 !important; padding: 5px 14px !important; font-size: .84rem; box-shadow: none !important; }}
.st-key-page button:hover, .st-key-viewbar button:hover {{ color: {TEXT} !important; }}
.st-key-page button[aria-checked="true"], .st-key-viewbar button[aria-checked="true"],
.st-key-page button[aria-pressed="true"], .st-key-viewbar button[aria-pressed="true"] {{
    background: #173048 !important; color: #BEE8FF !important; box-shadow: inset 0 0 0 1px #2C4262 !important; }}
.st-key-page button p, .st-key-viewbar button p {{ font-size: .84rem; }}
/* 왼쪽 카드 */
.gcard {{ border: 1px solid; border-radius: 12px; padding: .85rem 1rem .8rem 1rem; }}
.gcard .lbl {{ font-size: .76rem; opacity: .85; }}
.gcard .row {{ display: flex; align-items: baseline; gap: .8rem; margin-top: .1rem; flex-wrap: wrap; }}
.gcard .g {{ font-size: 2.5rem; font-weight: 700; line-height: 1.08; }}
.gcard .q {{ font-size: .82rem; }}
.gcard .mean {{ font-size: .84rem; margin-top: .25rem; line-height: 1.45; }}
.scale {{ display: flex; gap: 4px; margin-top: .6rem; }}
.scale div {{ flex: 1; height: 6px; border-radius: 3px; background: #24324A; }}
.scalelbl {{ display: flex; justify-content: space-between; font-size: .68rem; color: {MUTED}; margin-top: .25rem; }}
.hh {{ font-size: 1rem; font-weight: 600; color: {TEXT}; margin: .7rem 0 .2rem 0; }}
.hh span {{ color: {MUTED}; font-weight: 400; font-size: .82rem; }}
/* 입력 카드 (시안 A: 이름과 큰 숫자 → 슬라이더 → 최솟값·최댓값) */
.st-key-inputs {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: .8rem 1rem .9rem 1rem; gap: 0 !important; }}
.ihead {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: .55rem; }}
.ihead span {{ font-size: .9rem; font-weight: 600; color: {TEXT}; }}
.ihead small {{ font-size: .7rem; color: {MUTED}; }}
.slrow {{ display: flex; justify-content: space-between; align-items: baseline; padding-bottom: .25rem; }}
.slrow .nm b {{ font-size: .88rem; font-weight: 600; color: {TEXT}; }}
.slrow .nm span {{ font-size: .74rem; color: {MUTED}; margin-left: 5px; }}
.slrow .v {{ font-size: 1.15rem; font-weight: 700; color: {TEXT}; }}
.slrow .v small {{ font-size: .7rem; color: {MUTED}; font-weight: 500; margin-left: 2px; }}
.st-key-inputs div[data-testid="stSlider"] {{ margin: -.3rem 0 -.25rem 0; }}
.st-key-inputs [data-testid="stMarkdownContainer"] p {{ margin: 0; }}
.st-key-inputs [data-testid="stSliderThumbValue"], .st-key-inputs [data-testid="stSliderTickBar"] {{ display: none; }}
.st-key-inputs [role="slider"] {{ width: 16px; height: 16px; background: #E6F6FF; border: 3px solid {ACCENT}; box-shadow: none; }}
.rng {{ display: flex; justify-content: space-between; font-size: .66rem; color: #64748B; padding-bottom: .7rem; }}
.ilbl {{ font-size: .74rem; color: {MUTED}; padding: .1rem 0 .45rem 0; }}
/* 입력 카드 안 각 줄의 높이를 글자 크기에 맞게 고정 (줄끼리 겹치지 않게) */
.st-key-inputs [data-testid="stElementContainer"]:has(.slrow) {{ height: 1.75rem !important; }}
.st-key-inputs [data-testid="stElementContainer"]:has(.rng) {{ height: 1.55rem !important; }}
.st-key-inputs [data-testid="stElementContainer"]:has(.ilbl) {{ height: 1.5rem !important; }}
.st-key-inputs [data-testid="stElementContainer"]:has(.ihead) {{ height: 1.9rem !important; }}
.st-key-presets button {{ font-size: .8rem; padding: .3rem .4rem; min-height: 2.15rem; background: transparent; border: 1px solid {LINE}; color: #C9D6E6; }}
.st-key-presets button p {{ font-size: .8rem; }}
.live {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: .7rem 1rem; }}
.live .lbl {{ font-size: .74rem; color: {MUTED}; margin-bottom: .15rem; }}
.wp-live {{ font-size: .86rem; line-height: 1.6; color: #C9D6E6; }}
.wp-live b {{ color: {TEXT}; font-variant-numeric: tabular-nums; }}
.wp-live .wp-sub {{ color: {MUTED}; }}
.wp-live:has(.wp-js) .wp-init {{ display: none; }}   /* 3D 가 실시간 내용을 쓰면 처음 값은 숨김 */
/* 오른쪽 카드: 도구줄(3D 안) + 3D + 핵심 수치를 하나로 (시안 A) */
.st-key-viewcard {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; gap: 0 !important; }}
.st-key-viewbar {{ position: relative; height: 0; z-index: 5; overflow: visible; }}
.st-key-viewbar [data-testid="stElementContainer"] {{ position: absolute; left: 10px; top: 5px; width: auto !important; }}
/* 월파 모습: 브라우저 높이에 맞춰 늘고 줄어듦 (노트북에서도 스크롤 없이 보이게) */
.st-key-viewer iframe {{ height: calc(100vh - {VIEW_OFFSET}px) !important; min-height: 360px; border: none; border-radius: 0; background: {BG}; display: block; }}
.st-key-viewer [data-testid="stElementContainer"] {{ height: auto !important; }}   /* 감싸는 칸도 3D 높이를 따라가게 */
/* 핵심 수치 띠 */
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: {PANEL}; border-top: 1px solid {LINE}; }}
.kpi {{ padding: .75rem 1rem .8rem 1rem; border-right: 1px solid {LINE}; min-width: 0; }}
.kpi:last-child {{ border-right: none; }}
.kpi .lbl {{ font-size: .74rem; color: {MUTED}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .val {{ font-size: 1.45rem; font-weight: 700; color: {TEXT}; margin-top: .1rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .val small {{ font-size: .78rem; color: {MUTED}; font-weight: 500; margin-left: 3px; }}
/* 아래쪽·전문가 화면 공통 */
h1.t {{ font-size: 1.5rem; font-weight: 600; margin: 0; color: {TEXT}; }}
.card {{ border-left: 5px solid; padding: .45rem 0 .45rem 1rem; }}
.card .lbl {{ font-size: .8rem; color: {MUTED}; }}
.card .grade {{ font-size: 2.1rem; font-weight: 700; line-height: 1.15; }}
.card .mean {{ font-size: .95rem; color: {TEXT}; }}
.tile .lbl {{ font-size: .8rem; color: {MUTED}; }}
.tile .val {{ font-size: 1.5rem; font-weight: 600; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.tile .val small {{ font-size: .88rem; font-weight: 400; color: {MUTED}; }}
.tiles {{ display: flex; gap: 2rem; flex-wrap: wrap; margin-top: .3rem; }}
.pcts {{ display: flex; justify-content: center; gap: 1rem; font-size: .9rem; margin-top: -.4rem; }}
.pcts b {{ font-variant-numeric: tabular-nums; }}
.form {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: .5rem .9rem; margin: .1rem 0 .4rem 0; color: {TEXT}; }}
.premise {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: .7rem 1rem; color: {TEXT}; font-size: .92rem; }}
.premise .row {{ display: flex; flex-wrap: wrap; gap: .3rem 1.4rem; }}
hr.sep {{ border: none; border-top: 1px solid {LINE}; margin: 1.6rem 0 .4rem 0; }}
.vbox {{ background: {PANEL}; border: 1px solid {LINE}; border-left: 5px solid; border-radius: 8px; padding: .7rem 1rem; }}
.vbox .lbl {{ font-size: .8rem; color: {MUTED}; }}
.vrow {{ display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; margin: .35rem 0; }}
.chip {{ display: inline-block; padding: .18rem .7rem; border-radius: 4px; color: #fff; font-weight: 600; font-size: 1rem; }}
.chip small {{ font-weight: 400; opacity: .9; font-size: .78rem; margin-right: .35rem; }}
.verdict {{ font-size: 1.35rem; font-weight: 700; margin-top: .1rem; }}
.knn {{ display: flex; height: 22px; border-radius: 4px; overflow: hidden; margin: .35rem 0 .25rem 0; background: {PANEL}; }}
.knn div {{ height: 100%; }}
.vnote {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: .55rem .9rem; color: {TEXT}; font-size: .9rem; margin-top: .5rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# 불러오기
# ---------------------------------------------------------------------
@st.cache_resource
def load():
    cfg = ot.load_config()
    models = joblib.load(ot.path_of(cfg, "model"))
    with open(ot.path_of(cfg, "model_meta"), encoding="utf-8") as f:
        meta = json.load(f)
    return cfg, models, meta


try:
    cfg, models, meta = load()
except FileNotFoundError as e:
    st.error(f"필요한 파일이 없습니다: {e.filename}\n\n프로젝트 폴더에서 1차(step1_data/generate_data.py)와 2차(step2_model/train_model.py)를 먼저 실행하세요.")
    st.stop()

GN = cfg["grades"]["names"]
S = cfg["structure"]
CR = cfg["grades"]["criteria"]
H = S["water_depth_h"]
TB = meta["train_bounds"]
S_LO, S_HI = cfg["ranges"]["steepness"]


def full_proba(model, x, k):
    p = model.predict_proba(x)
    out = np.zeros((len(x), k))
    out[:, model.classes_.astype(int)] = p
    return out


@st.cache_data(show_spinner=False)
def verification_sets():
    """학습에 쓰지 않은 데이터 세 묶음에 AI 를 다시 돌려 정답(공식)과 비교한 표, 그리고 비슷한 조건을 찾을 학습 데이터."""
    data = pd.read_csv(ot.path_of(cfg, "scenarios"))
    sets = {}
    for name, df in (("시험", data[data["split"] == "test"]),
                     ("등급 경계 근처", pd.read_csv(ot.path_of(cfg, "eval_boundary"))),
                     ("학습 범위 밖", pd.read_csv(ot.path_of(cfg, "eval_outside")))):
        p = full_proba(models["grade"], ot.model_features(df["hs"], df["tp"], df["rc"]), 3)
        sets[name] = pd.DataFrame({"hs": df["hs"].values, "tp": df["tp"].values, "rc": df["rc"].values, "q": df["q"].values,
                                   "y": df["grade"].values.astype(int), "pred": p.argmax(1), "conf": p.max(1)})
    ref = data[data["split"] != "test"][["hs", "tp", "rc", "grade"]].reset_index(drop=True)
    return sets, ref


@st.cache_data(show_spinner=False)
def report_extra() -> dict:
    """2차 리포트(model_report.md)에 적힌 5겹 교차검증과 변수 중요도. (model_meta.json 에 있으면 그것을 먼저 씀)"""
    out = {"cv": meta.get("cv"), "importance": meta.get("importance")}
    if out["cv"] and out["importance"]:
        return out
    try:
        with open(os.path.join(os.path.dirname(ot.path_of(cfg, "model")), "model_report.md"), encoding="utf-8") as f:
            rep_json = json.loads(re.search(r"```json\n(.*?)\n```", f.read(), re.S).group(1))
        out["cv"] = out["cv"] or rep_json.get("5겹 교차검증")
        out["importance"] = out["importance"] or rep_json.get("특성 중요도")
    except (OSError, AttributeError, ValueError):
        pass
    if not out["importance"] and hasattr(models["grade"], "feature_importances_"):
        out["importance"] = dict(zip(ot.FEATURE_NAMES, models["grade"].feature_importances_.round(4).tolist()))
    return out


def fmt_q(q: float) -> str:
    if q <= 0:
        return "0"
    return f"{q:,.0f}" if q >= 100 else f"{q:.3g}"


def tp_bounds(hs: float) -> tuple[float, float]:
    """현재 파고에서 가능한 주기 범위 (파형경사 범위로부터), 0.1 s 단위."""
    lo = float(ot.tp_from_steepness(hs, S_HI))
    hi = float(ot.tp_from_steepness(hs, S_LO))
    return math.ceil(lo * 10) / 10, math.floor(hi * 10) / 10


def show_html(html: str, height: int):
    if hasattr(st, "iframe"):          # Streamlit 최신 버전
        st.iframe(html, height=height)
    else:                              # 이전 버전
        components.html(html, height=height)


def gauge(p: np.ndarray, title: str) -> go.Figure:
    """반원 게이지: 바늘 = 안전 0 · 주의 50 · 위험 100 을 등급 확률로 가중 평균한 위치."""
    score = float(50 * p[1] + 100 * p[2])
    fig = go.Figure()
    r0, r1 = 0.62, 1.0
    for i, (lo, hi) in enumerate([(0, 100 / 3), (100 / 3, 200 / 3), (200 / 3, 100)]):
        th = np.radians(np.linspace(180 - lo * 1.8, 180 - hi * 1.8, 40))
        xs = np.r_[r1 * np.cos(th), r0 * np.cos(th[::-1])]
        ys = np.r_[r1 * np.sin(th), r0 * np.sin(th[::-1])]
        fig.add_scatter(x=xs, y=ys, fill="toself", fillcolor=GRADE_COLORS[i], line=dict(color=BG, width=3),
                        mode="lines", hoverinfo="skip", showlegend=False)
        mid = np.radians(180 - (lo + hi) / 2 * 1.8)
        fig.add_annotation(x=1.17 * np.cos(mid), y=1.12 * np.sin(mid), text=GN[i], showarrow=False, font=dict(color=GRADE_COLORS[i], size=14))
    ang = np.radians(180 - score * 1.8)
    fig.add_scatter(x=[0, 0.9 * np.cos(ang)], y=[0, 0.9 * np.sin(ang)], mode="lines", line=dict(color=TEXT, width=5),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=16, color=TEXT), hoverinfo="skip", showlegend=False)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=14, color=TEXT)),
        height=210, margin=dict(l=10, r=10, t=36, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[-1.35, 1.35], visible=False, fixedrange=True),
        yaxis=dict(range=[-0.12, 1.3], visible=False, scaleanchor="x", fixedrange=True),
    )
    return fig


def pct_row(p: np.ndarray) -> str:
    return '<div class="pcts">' + "".join(
        f'<span style="color:{GRADE_COLORS[i]}">{GN[i]} <b>{p[i] * 100:.1f}%</b></span>' for i in range(3)) + "</div>"


# ---------------------------------------------------------------------
# 입력 값 준비 (슬라이더가 안 보이는 '전문가용 상세' 화면에서도 값이 유지되게)
# ---------------------------------------------------------------------
LOGO_A = (  # 팀 마크 (시안 A · 넘는 파도)
    '<svg width="34" height="34" viewBox="0 0 96 96" role="img" aria-label="월파고 마크">'
    '<rect x="2" y="2" width="92" height="92" rx="22" fill="#12395A"/>'
    '<rect x="64" y="50" width="10" height="34" rx="2" fill="#D9682B"/>'
    '<path d="M12 74 C 24 74, 28 44, 48 36 C 62 30, 76 34, 80 46 C 74 41, 64 42, 61 52" fill="none" stroke="#FFFFFF" '
    'stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M12 84 C 22 80, 32 80, 42 84 C 50 87, 56 87, 62 84" fill="none" stroke="#9CC8E8" stroke-width="4" stroke-linecap="round"/>'
    '<circle cx="78" cy="26" r="3.2" fill="#FFFFFF"/><circle cx="86" cy="34" r="2.4" fill="#FFFFFF"/><circle cx="70" cy="20" r="2" fill="#FFFFFF"/>'
    "</svg>"
)

hs_lo, hs_hi = math.ceil(TB["hs"][0] * 20) / 20, math.floor(TB["hs"][1] * 20) / 20
rc_lo, rc_hi = float(TB["rc"][0]), float(TB["rc"][1])
dflt = cfg["dashboard"]["default"]
st.session_state.setdefault("hs", float(np.clip(dflt["hs"], hs_lo, hs_hi)))
st.session_state.setdefault("tp", float(dflt["tp"]))
st.session_state.setdefault("rc", float(np.clip(dflt["rc"], rc_lo, rc_hi)))
for _k in ("hs", "tp", "rc"):          # 슬라이더를 그리지 않는 화면에서도 값이 지워지지 않게 (Streamlit 위젯 값 유지)
    st.session_state[_k] = st.session_state[_k]

PRESETS = {   # 시나리오 버튼: 이름 → (config 키, 도움말)
    "태풍 차바 2016": ("chaba", "태풍 차바(2016) 당시 조건"),
    "평상시": ("normal", "평상시 너울과 평균해면 [가정 값 포함]"),
    "극한 조건": ("extreme", "입력 범위 안에서 가장 많이 넘치는 조합"),
}


def apply_preset(key: str):
    """시나리오 값으로 슬라이더를 맞춤 (위젯이 그려지기 전에 실행되는 콜백). 주기는 그 파고에서 가능한 범위로 줄임."""
    v = cfg["dashboard"][key]
    hs_v = float(np.clip(v["hs"], hs_lo, hs_hi))
    t_lo_v, t_hi_v = tp_bounds(hs_v)
    st.session_state.hs = hs_v
    st.session_state.tp = float(np.clip(v["tp"], t_lo_v, t_hi_v))
    st.session_state.rc = float(np.clip(v["rc"], rc_lo, rc_hi))


# ---------------------------------------------------------------------
# 머리줄: 마크·제목 | 화면 선택 | 상태
# ---------------------------------------------------------------------
PAGES = ["한눈에 보기", "전문가용 상세"]
with st.container(key="topbar"):     # 화면 맨 위 전체 폭 머리줄 (CSS 로 배경·아래 선)
    h1, h2, h3 = st.columns([2.75, 1.75, 4.5], vertical_alignment="center", gap="small")
    with h1:
        st.markdown(
            '<div class="brand">' + LOGO_A + '<span class="team">월파고</span><span class="bar"></span>'
            '<div><div class="t">마린시티 호안 월파 위험 예측</div><div class="s">부산 해운대 · TTP 16 t 경사식 호안</div></div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        page = st.segmented_control("화면", PAGES, default=PAGES[0], key="page", required=True, label_visibility="collapsed")
    pills_box = h3.container()    # 계산이 끝난 뒤 채움

# ---------------------------------------------------------------------
# 한눈에 보기: 왼쪽(등급·입력·파도 상황) | 오른쪽(월파 모습·핵심 수치)
# ---------------------------------------------------------------------
if page == PAGES[0]:
    col_in, col_view = st.columns([1, 3.15], gap="medium")
    with col_in:
        grade_box = st.container()                # 등급 카드 (계산 뒤 채움)
        with st.container(key="inputs"):
            st.markdown('<div class="ihead"><span>입력 조건</span><small>범위 안에서만 입력됩니다</small></div>', unsafe_allow_html=True)
            t_lo, t_hi = tp_bounds(st.session_state.hs)
            st.session_state.tp = float(np.clip(st.session_state.tp, t_lo, t_hi))

            def slider_row(name: str, sym: str, key: str, lo: float, hi: float, step: float, fmt: str, unit: str, tip: str, rng_note: str = ""):
                """시안 A 모양: 이름과 큰 숫자 한 줄 → 슬라이더 → 최솟값·최댓값 한 줄"""
                st.markdown(
                    f'<div class="slrow" title="{tip}"><span class="nm"><b>{name}</b><span>{sym}</span></span>'
                    f'<span class="v mono">{fmt % st.session_state[key]}<small>{unit}</small></span></div>',
                    unsafe_allow_html=True,
                )
                st.slider(f"{name} {sym} ({unit})", lo, hi, step=step, key=key, label_visibility="collapsed")
                st.markdown(f'<div class="rng mono"><span>{lo:g}</span><span>{hi:g}{rng_note}</span></div>', unsafe_allow_html=True)

            slider_row("파고", "Hs", "hs", hs_lo, hs_hi, 0.05, "%.2f", "m", "호안 바로 앞 파도 높이")
            slider_row("주기", "Tp", "tp", t_lo, t_hi, 0.1, "%.1f", "s", "파도 하나가 지나가는 시간 (가능한 범위는 파고에 따라 바뀜)", " (파고에 따라 바뀜)")
            slider_row("여유고", "Rc", "rc", rc_lo, rc_hi, 0.05, "%.2f", "m", "호안(방파벽) 꼭대기와 바닷물 높이의 차이")
            st.markdown('<div class="ilbl">시나리오</div>', unsafe_allow_html=True)
            with st.container(horizontal=True, gap="small", key="presets"):
                for name, (k, tip) in PRESETS.items():
                    v = cfg["dashboard"][k]
                    st.button(name, on_click=apply_preset, args=(k,), width="stretch", key=f"pre_{k}",
                              help=f"{tip}: 파고 {v['hs']} m · 주기 {v['tp']:g}초 · 여유고 {v['rc']} m")
            # 지금 입력이 시나리오 값과 같으면 그 버튼을 켜진 모양으로 (시안 A)
            for name, (k, tip) in PRESETS.items():
                v = cfg["dashboard"][k]
                hv = float(np.clip(v["hs"], hs_lo, hs_hi))
                tv = float(np.clip(v["tp"], *tp_bounds(hv)))
                if (abs(st.session_state.hs - hv) < 1e-6 and abs(st.session_state.tp - tv) < 1e-6
                        and abs(st.session_state.rc - float(np.clip(v["rc"], rc_lo, rc_hi))) < 1e-6):
                    st.html(f"<style>.st-key-pre_{k} button {{ border-color: #2F6E93 !important; background: #0F2A3D !important; color: #BEE8FF !important; }}</style>")
        live_box = st.container()                 # 지금 파도 상황 (계산 뒤 채움)
else:
    t_lo, t_hi = tp_bounds(st.session_state.hs)

hs = float(st.session_state.hs)
tp = float(np.clip(st.session_state.tp, t_lo, t_hi))
rc = float(st.session_state.rc)

# 계산
xf = ot.model_features([hs], [tp], [rc])
p_ai = full_proba(models["grade"], xf, 3)[0]
p_bld_ai = float(full_proba(models["building"], xf, 2)[0][1])
g_ai = int(np.argmax(p_ai))
q = float(ot.mean_discharge([hs], [tp], [rc], cfg)[0])
unc = ot.formula_uncertainty(hs, tp, rc, cfg, cfg["dashboard"]["mc_samples"])
d = ot.derived(np.array([hs]), np.array([tp]), cfg)
gf = float(d["gamma_f_used"][0])
_, sm = section2d.build_section(cfg, hs, tp, rc, False, q, g_ai)
ev = sm["events"]
g_formula = int(ot.grade([q], [hs], cfg)[0])
rise = max(sm["z_ru"] - sm["crest"], 0) * 1.05
BANNER = ["#1E7F5C", "#8A6100", "#C0392B"]          # 흰 글자가 잘 보이는 등급 색 (칩)

with pills_box:
    same = g_ai == g_formula
    acc = meta["test"]["등급 정확도"]
    st.markdown(
        '<div class="pills">'
        f'<div class="pill"><span class="dot" style="background:{GRADE_COLORS[0] if same else GRADE_COLORS[1]};'
        f'box-shadow:0 0 8px {GRADE_COLORS[0] if same else GRADE_COLORS[1]}"></span>'
        + ("AI 판정 = 공식 판정" if same else f"공식 판정은 <b>{GN[g_formula]}</b> (등급 경계 근처)") + "</div>"
        f'<div class="pill">Random Forest · 시험 정확도 <b class="mono">{acc:.1%}</b></div></div>',
        unsafe_allow_html=True,
    )

if page == PAGES[0]:
    with grade_box:
        lit = "".join(
            f'<div style="background:{GRADE_COLORS[i]};box-shadow:0 0 10px {GRADE_COLORS[i]}88"></div>' if i == g_ai
            else f'<div style="background:{GRADE_SOFT[i]}"></div>' for i in range(3))
        st.markdown(
            f'<div class="gcard" style="background:linear-gradient(180deg,{GRADE_SOFT[g_ai]} 0%,{PANEL} 90%);border-color:{GRADE_COLORS[g_ai]}55">'
            f'<div class="lbl" style="color:{GRADE_TEXT[g_ai]}">현재 위험 등급 · AI 확신도 {p_ai.max():.0%}</div>'
            f'<div class="row"><div class="g" style="color:{GRADE_COLORS[g_ai]}">{GN[g_ai]}</div>'
            f'<div class="q mono" style="color:{GRADE_TEXT[g_ai]}">평균 월파량 {"월파 없음" if unc["q_median"] <= 0 else fmt_q(unc["q_median"]) + " l/s/m"}</div></div>'
            f'<div class="mean" style="color:{GRADE_TEXT[g_ai]}">{GRADE_MEANING[g_ai]}</div>'
            f'<div class="scale">{lit}</div>'
            f'<div class="scalelbl"><span>안전 &lt;{CR["vehicle"]:g}</span><span>주의</span><span>위험 ≥{CR["hinterland"]:g} l/s/m</span></div></div>',
            unsafe_allow_html=True,
        )
    with live_box:   # 3D 화면에서 없앤 설명 상자 내용 (3D 가 돌아가는 동안 3D 장면이 실시간으로 바꿔 씀)
        live0 = (
            f"1시간 동안 파도 <b>{ev['nw']:,.0f}</b>개 중 약 <b style=\"color:{GRADE_TEXT[2]}\">{ev['now']:,.0f}</b>개가 호안을 넘음<br>"
            + (f"큰 파도는 호안 위로 <b>{rise:.1f} m</b> 솟구침" if rise > 0.05 else "큰 파도도 호안을 넘지 못함")
        )
        st.markdown(
            f'<div class="live"><div class="lbl">지금 파도 상황 (실시간)</div><div class="wp-live"><div class="wp-init">{live0}</div></div></div>',
            unsafe_allow_html=True,
        )

    with col_view, st.container(key="viewcard"):     # 시안 A: 도구줄 + 3D + 핵심 수치를 한 카드로
        with st.container(key="viewbar"):           # 3D 안 도구줄 왼쪽 빈자리에 겹쳐 놓음 (CSS)
            view = st.segmented_control("보기", ["3D 풍경", "3D 수조", "2D 단면"], default="3D 풍경", key="view",
                                        required=True, label_visibility="collapsed")
        scene_p = threescene.params(cfg, hs, tp, rc, mode="tank" if view == "3D 수조" else "open")
        with st.container(key="viewer"):
            if view.startswith("3D"):   # 보이는 그림만 만든다 (풍경: 실제 모습 · 수조: 호안 30 m 를 잘라 유리 수조에 담은 모형)
                show_html(threescene.build_html(scene_p), VIEW_H)
            else:   # 2D 시뮬레이션: 물을 입자로 나눠 직접 계산 (시제품)
                show_html(section_sim.build_html(round(hs, 2), round(tp, 1), round(rc, 2), q), VIEW_H)

        zn = scene_p["zone"]
        bad = [n for n, k in (("보행로", "walk_bad"), ("도로", "road_bad"), ("건물 앞", "bld_bad")) if zn[k]]
        zone_big = " · ".join(bad) if bad else "없음"
        zone_col = GRADE_TEXT[2] if bad else GRADE_TEXT[0]
        d10 = sm["dist"].get(0.1)
        st.markdown(
            '<div class="kpis">'
            f'<div class="kpi"><div class="lbl">호안 위로 솟구치는 높이 (큰 파도)</div><div class="val mono">{rise:.1f}<small>m</small></div></div>'
            f'<div class="kpi"><div class="lbl">1시간 동안 넘어온 물 (호안 1 m당)</div><div class="val mono">{ev["volume_l"]:,.0f}<small>L</small></div></div>'
            f'<div class="kpi"><div class="lbl">넘친 물이 떨어지는 거리 (방파벽 뒤)</div><div class="val mono">{"-" if d10 is None else f"{d10:.1f}"}<small>{"" if d10 is None else "m"}</small></div></div>'
            f'<div class="kpi"><div class="lbl">위험한 구역</div><div class="val" style="color:{zone_col};font-size:1.15rem;margin-top:.3rem">{zone_big}</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    # 첫 화면 아래: AI 와 공식이 각각 본 등급 가능성 + 나머지 수치
    st.markdown('<div class="hh" style="margin-top:1.4rem">등급 가능성 <span>(AI와 경험식이 각각 본 안전·주의·위험 확률)</span></div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns([1, 1, 1.25], gap="large")
    with g1:
        st.plotly_chart(gauge(p_ai, "AI (Random Forest)"), width="stretch", config={"displayModeBar": False})
        st.markdown(pct_row(p_ai), unsafe_allow_html=True)
    with g2:
        st.plotly_chart(gauge(unc["p_grade"], "경험식 (공식 오차 반영)"), width="stretch", config={"displayModeBar": False})
        st.markdown(pct_row(unc["p_grade"]), unsafe_allow_html=True)
    with g3:
        st.markdown(
            '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.3rem 1.6rem;margin-top:2.2rem">'
            f'<div class="tile"><div class="lbl">1시간 동안 호안을 넘은 파도</div><div class="val">{ev["now"]:,.0f} <small>개 / {ev["nw"]:,.0f}개 중</small></div></div>'
            f'<div class="tile"><div class="lbl">가장 큰 파도 한 번의 물 (호안 1 m당)</div><div class="val">{ev["vmax_l"]:,.0f} <small>L</small></div></div>'
            f'<div class="tile"><div class="lbl">평균 월파량</div><div class="val">{"월파 없음" if unc["q_median"] <= 0 else fmt_q(unc["q_median"]) + " <small>l/s/m</small>"}</div></div>'
            f'<div class="tile"><div class="lbl">건물 피해 가능성 (AI)</div><div class="val">{p_bld_ai:.0%}</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
    st.caption("공식, 계산 과정, AI 검증은 위쪽 '전문가용 상세' 화면에 있습니다. 3D·2D 그림은 EurOtop 공식으로 계산한 높이와 물의 양을 그린 개념 시각화입니다 (실제 물 흐름 시뮬레이션은 아님). "
               "차는 물 깊이×유속이 차종별 기준(호주 ARR 지침)을 넘으면 밀립니다.")

if page == PAGES[1]:
    st.markdown(
        f'<div style="background:{PANEL};border:1px solid {LINE};border-radius:10px;padding:.7rem 1.1rem;display:flex;flex-wrap:wrap;gap:.5rem 1.6rem;align-items:center;margin-bottom:.8rem">'
        f'<span style="background:{BANNER[g_ai]};color:#fff;font-weight:700;padding:.15rem .8rem;border-radius:6px">{GN[g_ai]}</span>'
        f'<span>파고 Hs <b class="mono">{hs:.2f} m</b></span><span>주기 Tp <b class="mono">{tp:.1f} s</b></span><span>여유고 Rc <b class="mono">{rc:.2f} m</b></span>'
        f'<span style="color:{MUTED}">건물 피해 가능성 {p_bld_ai:.0%} · 입력은 \'한눈에 보기\' 화면에서 바꿉니다</span></div>',
        unsafe_allow_html=True,
    )
    # ---------------------------------------------------------------------
    # 위험 표시
    # ---------------------------------------------------------------------
    q_med = unc["q_median"]
    rng_txt = "월파 없음" if unc["q_p95"] <= 0 else f"{fmt_q(unc['q_p05'])} ~ {fmt_q(unc['q_p95'])} <small>l/s/m</small>"
    c2, c3 = st.columns([1, 1.3], gap="large")
    with c2:
        st.markdown(
            f'<div class="tile"><div class="lbl">평균 월파량 (호안 1 m당 1초에 넘어오는 물)</div>'
            f'<div class="val">{"월파 없음" if q_med <= 0 else fmt_q(q_med) + " <small>l/s/m</small>"}</div></div>'
            f'<div class="tile" style="margin-top:.6rem"><div class="lbl">월파량 90% 범위 (공식 계수 오차 반영)</div><div class="val">{rng_txt}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(f'<div class="form">{sm["form"]}</div>', unsafe_allow_html=True)
        st.markdown('<div class="tile"><div class="lbl">적용 공식</div></div>', unsafe_allow_html=True)
        st.latex(r"\frac{q}{\sqrt{g\,H_{m0}^{3}}} = 0.09\,e^{-\left(1.5\,\frac{R_c}{H_{m0}\,\gamma_f\,\gamma_\beta}\right)^{1.3}}")

    # ---------------------------------------------------------------------
    # AI 검증: (1) 지금 입력에서 AI 와 공식이 같은 답을 내는가 (2) 학습에 쓰지 않은 데이터 전체에서 얼마나 맞는가
    # ---------------------------------------------------------------------
    st.markdown('<hr class="sep">', unsafe_allow_html=True)
    st.markdown('<div class="hh">AI 검증 <span>(이 AI의 답을 믿어도 되는지 확인)</span></div>', unsafe_allow_html=True)
    vsets, vref = verification_sets()
    extra = report_extra()
    g_true = int(ot.grade([q], [hs], cfg)[0])
    agree = g_true == g_ai

    # 가장 가까운 등급 경계까지의 여유 (월파량이 경계의 몇 배 떨어져 있는지)
    bounds = [("안전·주의 경계", CR["vehicle"]), ("주의·위험 경계", CR["hinterland"])]
    if q > 0:
        b_name, b_val = min(bounds, key=lambda b: abs(math.log10(q / b[1])))
        ratio = max(q / b_val, b_val / q)
        margin_val = f"{ratio:,.1f} <small>배</small>" if ratio < 100 else f"{ratio:,.0f} <small>배</small>"
        margin_lbl = f"{b_name}({b_val:g} l/s/m)에서 떨어진 정도"
    else:
        ratio = float("inf")
        margin_val, margin_lbl = "월파 없음", f"가장 낮은 경계({CR['vehicle']:g} l/s/m)에도 못 미침"
    near_boundary = ratio < 2

    # 비슷한 학습 데이터 20건의 정답
    span = {k: max(TB[k][1] - TB[k][0], 1e-9) for k in ("hs", "tp", "rc")}
    dist = ((vref["hs"] - hs) / span["hs"]) ** 2 + ((vref["tp"] - tp) / span["tp"]) ** 2 + ((vref["rc"] - rc) / span["rc"]) ** 2
    near = vref.loc[dist.nsmallest(20).index, "grade"].astype(int)
    knn = [int((near == i).sum()) for i in range(3)]

    chip = lambda who, g: f'<span class="chip" style="background:{GRADE_COLORS[g]}"><small>{who}</small>{GN[g]}</span>'  # noqa: E731
    t, bt, ot_ = meta["test"], meta["boundary_test"], meta["outside_test"]
    miss = t["위험을 안전으로 오판"] + bt["위험을 안전으로 오판"] + ot_["위험을 안전으로 오판"]
    macro_f1 = next(value for name, value in t.items() if "F1" in name)
    n_all = t["건수"] + bt["건수"] + ot_["건수"]
    v_col = GRADE_COLORS[0] if agree else GRADE_COLORS[2]

    # (1) 한눈에 보는 세 가지
    k1, k2, k3 = st.columns(3, gap="large")
    with k1:
        st.markdown(
            f'<div class="vbox" style="border-left-color:{v_col}"><div class="lbl">① 지금 입력 조건</div>'
            f'<div class="vrow">{chip("AI", g_ai)}<span style="color:{MUTED};font-size:1.2rem">{"=" if agree else "≠"}</span>{chip("공식", g_true)}</div>'
            f'<div class="verdict" style="color:{v_col}">{"AI와 공식의 답이 같습니다" if agree else "AI와 공식의 답이 다릅니다"}</div>'
            f'<div class="lbl">{"" if agree else "이럴 때는 공식 결과를 기준으로 판단하세요."}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="vbox" style="border-left-color:{ACCENT}"><div class="lbl">② 공식과 얼마나 일치하나</div>'
            f'<div class="verdict" style="font-size:2rem;color:{TEXT}">macro-F1 {macro_f1:.3f}</div>'
            f'<div class="lbl">(시험 정확도 {t["등급 정확도"]:.1%})</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="vbox" style="border-left-color:{GRADE_COLORS[0] if miss == 0 else GRADE_COLORS[2]}"><div class="lbl">③ 가장 위험한 실수</div>'
            f'<div class="verdict" style="font-size:2rem;color:{TEXT}">{miss}건 <span style="font-size:.9rem;font-weight:400;color:{MUTED}">/ {n_all}건 중</span></div>'
            f'<div class="lbl">실제는 \'위험\'인데 AI가 \'안전\'이라고 답한 경우</div></div>',
            unsafe_allow_html=True,
        )

    # (2) 국가 기준 항목으로 스스로 점검 — TTA 단체표준 「인공지능 시스템 신뢰성 제고를 위한 요구사항」(TTAK.KO-10.1497) 의 15개 요구사항
    #     ※ 제3자 인증이 아니라 팀이 스스로 점검한 결과. 항목 이름은 표준의 요구사항 제목, 오른쪽은 이 프로젝트에서 한 일
    CHECK = [
        ("AI 시스템 위험관리 계획 및 수행", "일부 충족", "가장 위험한 실수(위험을 안전으로 답함)를 정해 따로 세고, AI와 공식이 다르면 공식을 따르게 함. 문서로 된 위험관리 계획은 없음"),
        ("AI 거버넌스 체계 구성", "해당 없음", "기업 조직을 위한 항목 (학생 팀 프로젝트)"),
        ("AI 시스템의 신뢰성 테스트 계획 수립", "충족", f"시험 {t['건수']}건, 등급 경계 근처 {bt['건수']}건, 학습 범위 밖 {ot_['건수']}건, 5겹 교차검증으로 나누어 시험"),
        ("AI 시스템의 추적가능성 및 변경이력 확보", "충족", "코드·데이터를 GitHub에 공개, 난수 시드를 고정해 같은 결과가 다시 나옴, 파일마다 변경 기록"),
        ("데이터의 활용을 위한 상세 정보 제공", "충족", "학습 데이터를 만든 공식·범위·나눈 비율을 문서와 확인용 엑셀로 공개"),
        ("데이터 견고성 확보를 위한 이상 데이터 점검", "충족", "실제로 생길 수 있는 파고·주기 조합(파형경사 범위)만 만들어 학습"),
        ("수집·가공된 학습데이터의 편향 제거", "충족", "세 등급이 고르게 들어가도록 나누고, 헷갈리기 쉬운 등급 경계 근처 자료를 따로 보강"),
        ("AI 오픈소스 라이브러리의 보안성 및 호환성 점검", "일부 충족", "쓰는 라이브러리 목록을 공개(requirements.txt). 버전 고정과 보안 점검은 하지 않음"),
        ("AI 모델의 편향 제거", "해당 없음", "사람을 평가하거나 차별할 수 있는 AI가 아님 (등급별 정답률은 고르게 나옴)"),
        ("AI 모델 공격에 대한 방어 대책 수립", "일부 충족", "입력을 가능한 범위의 슬라이더 3개로 제한. 별도의 공격 시험은 하지 않음"),
        ("AI 모델 명세 및 추론 결과에 대한 설명 제공", "충족", "등급별 확률, 계산 과정, AI가 중요하게 본 값을 화면에 표시"),
        ("AI 시스템 구현 시 발생 가능한 편향 제거", "해당 없음", "사람을 대상으로 하지 않음"),
        ("AI 시스템의 안전모드 구현 및 문제발생 알림절차 수립", "충족", "AI와 공식의 답이 다르면 화면에 알리고 공식 결과를 기준으로 안내"),
        ("AI 시스템의 설명에 대한 사용자의 이해도 제고", "충족", "전문 용어 옆에 쉬운 풀이, 2D·3D로 넘치는 모습을 보여 줌"),
        ("서비스 제공 범위 및 상호작용 대상에 대한 설명 제공", "충족", "쓸 수 있는 조건(단면·수심·조도계수 고정, 입력 범위)을 '전제 조건'에 밝힘"),
    ]
    n_ok, n_part, n_na = (sum(c[1] == k for c in CHECK) for k in ("충족", "일부 충족", "해당 없음"))
    st.markdown(
        f'<div class="vnote" style="margin-top:.9rem"><b>국가 기준 항목으로 자가점검</b> &nbsp; 충족 <b style="color:{GRADE_COLORS[0]}">{n_ok}</b> · 일부 충족 <b style="color:{GRADE_COLORS[1]}">{n_part}</b> · 해당 없음 <b>{n_na}</b> '
        f'<span style="color:{MUTED}">(전체 {len(CHECK)}개 항목)</span><br>'
        f'<span style="color:{MUTED};font-size:.84rem">기준: TTA 단체표준 「인공지능 시스템 신뢰성 제고를 위한 요구사항」(TTAK.KO-10.1497). '
        '외부 기관의 인증을 받은 것이 아니라, 이 기준의 항목에 맞춰 팀이 스스로 점검한 결과입니다.</span></div>',
        unsafe_allow_html=True,
    )
    with st.expander("자가점검표 보기 (15개 항목)"):
        st.table(pd.DataFrame([(i + 1, a, b, c) for i, (a, b, c) in enumerate(CHECK)], columns=["번호", "요구사항", "결과", "이 프로젝트에서 한 일"]).set_index("번호"))

    # (3) 자세한 내용은 접어 둠
    with st.expander("자세한 검증 결과 보기 (지금 입력의 근거 · 전체 시험 결과 · 틀리는 조건)"):
        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown(
                f'<div class="tile"><div class="lbl">AI 확신도 (고른 등급에 준 확률)</div><div class="val">{p_ai.max():.0%}</div></div>'
                f'<div class="tile" style="margin-top:.6rem"><div class="lbl">{margin_lbl}</div><div class="val">{margin_val}</div>'
                f'<div class="lbl">1배에 가까울수록 경계 근처 (AI가 틀리기 쉬움)</div></div>',
                unsafe_allow_html=True,
            )
        with d2:
            bars = "".join(f'<div style="width:{n * 5}%;background:{GRADE_COLORS[i]}"></div>' for i, n in enumerate(knn) if n)
            txt = " · ".join(f'<b style="color:{GRADE_COLORS[i]}">{GN[i]} {n}건</b>' for i, n in enumerate(knn) if n)
            st.markdown(
                f'<div class="tile"><div class="lbl">가장 비슷한 학습 데이터 20건의 정답</div><div class="knn">{bars}</div>'
                f'<div style="font-size:.95rem">{txt}</div>'
                f'<div class="lbl" style="margin-top:.25rem">AI가 배운 자료 가운데 지금 조건과 파고·주기·여유고가 가장 가까운 20건</div></div>',
                unsafe_allow_html=True,
            )
        # 전체 검증 결과
        cv = extra.get("cv") or {}
        cv_tile = (f'<div class="tile"><div class="lbl">5겹 교차검증 정확도 (자료를 5번 바꿔 가며 확인)</div><div class="val">{cv["정확도 평균"]:.1%} <small>± {cv["정확도 표준편차"]:.1%}</small></div></div>'
                   if cv else "")
        st.markdown(
            f'<div class="lbl" style="font-size:.95rem;font-weight:600;color:{TEXT};margin-top:1.1rem">학습에 쓰지 않은 데이터로 본 전체 결과</div>'
            '<div class="tiles">'
            f'<div class="tile"><div class="lbl">macro-F1 (시험 {t["건수"]}건)</div><div class="val">{macro_f1:.3f} <small>(시험 정확도 {t["등급 정확도"]:.1%})</small></div></div>'
            f'<div class="tile"><div class="lbl">위험을 안전으로 잘못 본 경우</div><div class="val">{t["위험을 안전으로 오판"] + bt["위험을 안전으로 오판"] + ot_["위험을 안전으로 오판"]} <small>건 / {t["건수"] + bt["건수"] + ot_["건수"]}건 중</small></div></div>'
            f'<div class="tile"><div class="lbl">등급 경계 근처만 모은 시험 ({bt["건수"]}건)</div><div class="val">{bt["등급 정확도"]:.1%}</div></div>'
            f'<div class="tile"><div class="lbl">학습 범위 밖 시험 ({ot_["건수"]}건)</div><div class="val">{ot_["등급 정확도"]:.1%}</div></div>'
            + cv_tile + '</div><div style="height:.9rem"></div>',
            unsafe_allow_html=True,
        )

        vset = st.radio("검증 데이터", list(vsets), horizontal=True, key="vset",
                        help="시험: 학습 자료와 같은 방식으로 만든 뒤 따로 떼어 둔 자료 · 등급 경계 근처: 일부러 헷갈리는 조건만 모은 자료 · 학습 범위 밖: AI가 배운 범위를 벗어난 조건")
        vd = vsets[vset]
        wrong = vd[vd["y"] != vd["pred"]]
        tab_cm, tab_where, tab_rel, tab_imp, tab_how = st.tabs(["정답과 예측 비교표", "어디서 틀리나", "확률을 믿어도 되나", "AI가 중요하게 본 값", "검증 방법과 한계"])
        PLOT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        with tab_cm:
            cm = np.array([[int(((vd["y"] == i) & (vd["pred"] == j)).sum()) for j in range(3)] for i in range(3)])
            fig_cm = go.Figure(go.Heatmap(z=cm, x=[f"AI 예측 {g}" for g in GN], y=[f"정답 {g}" for g in GN], text=cm, texttemplate="%{text}",
                                          textfont=dict(size=16, color=TEXT), colorscale=[[0, PANEL], [1, "#2B84C6"]], showscale=False))
            fig_cm.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed", color=TEXT), xaxis=dict(color=TEXT), **PLOT)
            st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False})
            under = int(((vd["y"] == 2) & (vd["pred"] < 2)).sum())
            st.caption(f"대각선(왼쪽 위 → 오른쪽 아래)이 맞힌 건수입니다. {len(vd)}건 중 {len(vd) - len(wrong)}건을 맞혔고 {len(wrong)}건이 틀렸습니다. "
                       f"실제 '위험'을 더 낮은 등급으로 본 경우는 {under}건이며, 모두 한 단계 아래인 '주의'로 본 것입니다." if under and int(((vd["y"] == 2) & (vd["pred"] == 0)).sum()) == 0
                       else f"대각선(왼쪽 위 → 오른쪽 아래)이 맞힌 건수입니다. {len(vd)}건 중 {len(vd) - len(wrong)}건을 맞혔고 {len(wrong)}건이 틀렸습니다.")
        with tab_where:
            fig_w = go.Figure()
            for i in range(3):
                okd = vd[(vd["y"] == i) & (vd["y"] == vd["pred"])]
                fig_w.add_scatter(x=okd["rc"] / okd["hs"], y=okd["hs"], mode="markers", marker=dict(size=5, color=GRADE_COLORS[i], opacity=0.45),
                                  name=f"맞힘 · {GN[i]}", hoverinfo="skip")
            if len(wrong):
                fig_w.add_scatter(x=wrong["rc"] / wrong["hs"], y=wrong["hs"], mode="markers",
                                  marker=dict(size=11, symbol="x", color="#F8FAFC", line=dict(width=1, color="#F8FAFC")), name="틀림",
                                  text=[f"정답 {GN[a]} → AI {GN[b]}<br>월파량 {fmt_q(qq)} l/s/m" for a, b, qq in zip(wrong["y"], wrong["pred"], wrong["q"])],
                                  hovertemplate="%{text}<extra></extra>")
            fig_w.add_scatter(x=[rc / hs], y=[hs], mode="markers", marker=dict(size=16, symbol="star", color=ACCENT, line=dict(color="#fff", width=1.5)),
                              name="지금 입력", hovertemplate="지금 입력<extra></extra>")
            fig_w.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1, font=dict(color=MUTED)),
                                xaxis=dict(title="무차원 여유고 (여유고 ÷ 파고)", gridcolor=GRID, color=MUTED, range=[0, min(float((vd["rc"] / vd["hs"]).max()) * 1.05, 10)]),
                                yaxis=dict(title="파고 Hs [m]", gridcolor=GRID, color=MUTED), **PLOT)
            st.plotly_chart(fig_w, width="stretch", config={"displayModeBar": False})
            if len(wrong):
                wq = wrong[wrong["q"] > 0]["q"].values
                close = int(sum(min(max(v / b, b / v) for _, b in bounds) < 2 for v in wq))
                st.caption(f"틀린 {len(wrong)}건 가운데 {close}건은 월파량이 등급 경계의 2배 이내인 조건입니다. "
                           "AI는 경계에서 먼 조건은 거의 틀리지 않고, 색이 바뀌는 경계선 위에서 틀립니다.")
            else:
                st.caption("이 데이터에서는 틀린 조건이 없습니다.")
        with tab_rel:
            va = pd.concat(list(vsets.values()), ignore_index=True)          # 묶음별로는 건수가 적어 세 검증 데이터를 합쳐서 봄
            hit = (va["y"] == va["pred"]).astype(float)
            edges = [0.0, 0.6, 0.7, 0.8, 0.9, 0.97, 1.0]
            xs, ys, ns, ece_all = [], [], [], 0.0
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (va["conf"] > lo) & (va["conf"] <= hi)
                if m.sum() >= 8:
                    xs.append(float(va.loc[m, "conf"].mean())); ys.append(float(hit[m].mean())); ns.append(int(m.sum()))
                    ece_all += m.mean() * abs(xs[-1] - ys[-1])
            fig_c = go.Figure()
            fig_c.add_scatter(x=[0.3, 1], y=[0.3, 1], mode="lines", line=dict(color="#8896A4", dash="dot", width=1), name="이상적인 선 (확률 = 실제 정답률)", hoverinfo="skip")
            fig_c.add_scatter(x=xs, y=ys, mode="lines+markers+text", line=dict(color=ACCENT, width=2.5), marker=dict(size=9), name="이 AI",
                              text=[f"{n}건" for n in ns], textposition="bottom right", textfont=dict(color=MUTED, size=11),
                              hovertemplate="AI 확신도 %{x:.0%}<br>실제 정답률 %{y:.0%}<extra></extra>")
            fig_c.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1, font=dict(color=MUTED)),
                                xaxis=dict(title="AI 확신도 (고른 등급에 준 확률)", tickformat=".0%", range=[0.3, 1.04], gridcolor=GRID, color=MUTED),
                                yaxis=dict(title="실제로 맞힌 비율", tickformat=".0%", range=[0.3, 1.04], gridcolor=GRID, color=MUTED), **PLOT)
            st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})
            low = int((va["conf"] <= 0.7).sum())
            st.caption(f"세 검증 데이터를 합친 {len(va)}건입니다. AI가 '90% 확실하다'고 한 조건들이 실제로 90%쯤 맞으면 점이 점선 위에 놓입니다. "
                       f"점선에 가까울수록 화면의 확률 %를 그대로 믿을 수 있습니다 (평균 차이 {ece_all:.3f}, 0에 가까울수록 좋음). "
                       f"점이 점선보다 위에 있으면 AI가 말한 확률보다 실제로 더 잘 맞는다는 뜻입니다(확률을 조심스럽게 매기는 편). "
                       f"확신도가 70% 이하인 조건은 {low}건뿐이라 그 구간의 점은 건수가 적어 들쭉날쭉합니다.")
        with tab_imp:
            imp = extra.get("importance") or {}
            names = {"rc_over_hs": "무차원 여유고 (여유고 ÷ 파고)", "hs": "파고", "tp": "주기", "rc": "여유고", "s_p": "파형경사 (파도의 가파른 정도)"}
            items = sorted(imp.items(), key=lambda kv: kv[1])
            fig_i = go.Figure(go.Bar(x=[v for _, v in items], y=[names.get(k, k) for k, _ in items], orientation="h", marker_color=ACCENT,
                                     text=[f"{v:.1%}" for _, v in items], textposition="outside", hoverinfo="skip"))
            fig_i.update_layout(height=260, margin=dict(l=0, r=40, t=10, b=0), xaxis=dict(tickformat=".0%", gridcolor=GRID, color=MUTED, range=[0, max(imp.values(), default=1) * 1.18]),
                                yaxis=dict(color=TEXT), **PLOT)
            st.plotly_chart(fig_i, width="stretch", config={"displayModeBar": False})
            st.caption("AI가 등급을 가를 때 어떤 값을 얼마나 썼는지입니다. 여유고가 파고의 몇 배인지(무차원 여유고)를 가장 많이 보는데, "
                       "이는 EurOtop 공식에서 월파량을 정하는 핵심 항(Rc/Hm0)과 같습니다. AI가 엉뚱한 값이 아니라 공식과 같은 원리로 판단한다는 뜻입니다.")
        with tab_how:
            st.markdown(
                f"- **정답은 무엇인가**: 실제 바다에서 잰 값이 아니라, EurOtop(2018) 공식으로 계산한 월파량을 국내 허용 월파량 기준(KDS 64 10 10)에 맞춘 등급입니다. "
                "따라서 이 검증은 *AI가 공식을 얼마나 정확히 따라 하는가*를 보여 줍니다.\n"
                f"- **학습과 검증을 나눔**: {len(vref) + t['건수']:,}건 중 시험용 {t['건수']}건은 학습에 쓰지 않고 따로 떼어 두었다가 마지막에 한 번만 채점했습니다.\n"
                f"- **어려운 문제만 따로 시험**: 등급이 바뀌는 경계 근처 {bt['건수']}건, 학습 범위를 벗어난 {ot_['건수']}건을 별도로 만들어 시험했습니다.\n"
                "- **5겹 교차검증**: 자료를 5등분해 4묶음으로 배우고 1묶음으로 시험하기를 5번 반복했습니다. 어느 묶음으로 시험해도 결과가 비슷하면 우연히 잘 나온 것이 아닙니다.\n"
                f"- **가장 위험한 실수를 따로 셈**: 실제는 '위험'인데 '안전'이라고 답하는 경우를 따로 세었고, 세 시험을 합쳐 {t['위험을 안전으로 오판'] + bt['위험을 안전으로 오판'] + ot_['위험을 안전으로 오판']}건입니다.\n"
                "- **한계**: 공식 자체에도 오차가 있습니다(위쪽 '월파량 90% 범위'). 단면·수심·조도계수가 전제 조건과 다르면 이 AI를 그대로 쓸 수 없습니다. "
                "AI와 공식의 답이 다를 때는 공식 결과를 기준으로 삼습니다."
            )
    st.caption("검증의 정답은 실측값이 아니라 EurOtop 공식 계산값입니다. 여기서 일치율은 'AI가 공식을 얼마나 잘 따라 하는가'를 뜻합니다.")

    # ---------------------------------------------------------------------
    # 아래: 허용 월파량 · 계산 과정 · 그래프 · 파라미터 · 전제 조건
    # ---------------------------------------------------------------------
    st.markdown('<hr class="sep">', unsafe_allow_html=True)
    st.markdown('<div class="hh">허용 월파량 <span>(국내 기준 KDS 64 10 10 : 2020 해설)</span></div>', unsafe_allow_html=True)
    ok = lambda lim: "넘음" if q >= lim else "이내"  # noqa: E731
    st.table(pd.DataFrame(
        [
            ["사람 기준", "보행해도 위험 없음", "3×10⁻⁵", f"{CR['pedestrian']:g}", ok(CR["pedestrian"])],
            ["차량 기준", "자동차 운전 가능", "2×10⁻⁵", f"{CR['vehicle']:g}", ok(CR["vehicle"])],
            ["가옥 기준", "가옥 위험 없음", "7×10⁻⁵", f"{CR['house']:g}", ok(CR["house"])],
            ["아무것도 없을 때 기준", "배후에 민가·공공시설 밀집", "0.01", f"{CR['hinterland']:g}", ok(CR["hinterland"])],
        ],
        columns=["기준", "뜻", "허용 월파량 (m³/m·s)", "허용 월파량 (l/s/m)", f"현재 ({fmt_q(q)} l/s/m)"],
    ).set_index("기준"))
    st.caption(f"등급: 안전 {CR['vehicle']:g} l/s/m 미만 · 주의 {CR['vehicle']:g} 이상 {CR['hinterland']:g} 미만 · 위험 {CR['hinterland']:g} 이상")

    st.markdown('<div class="hh">계산 과정 <span>(현재 값을 넣은 평균 월파량)</span></div>', unsafe_allow_html=True)
    a, b = cfg["formula"]["mean"]["a"], cfg["formula"]["mean"]["b"]
    gb = S["gamma_beta"]
    dim_raw = a * math.exp(-((b * max(rc, 0) / (hs * gf * gb)) ** 1.3))


    def sci(v: float) -> str:
        if v == 0:
            return "0"
        e = int(math.floor(math.log10(abs(v))))
        return rf"{v / 10**e:.3f}\times10^{{{e}}}"


    st.latex(rf"= 0.09\,\exp\!\left[-\left(1.5\times\frac{{{rc:.2f}}}{{{hs:.2f}\times{gf:.3f}\times{gb:.2f}}}\right)^{{1.3}}\right] = {sci(dim_raw)}")
    st.latex(rf"q = {sci(dim_raw)}\times\sqrt{{9.81\times{hs:.2f}^{{3}}}}\times1000 = {dim_raw * math.sqrt(ot.G * hs**3) * 1000:.3g}\ \mathrm{{l/s/m}}")
    if q <= 0:
        st.markdown(f"→ {cfg['formula']['zero_q_lsm']} l/s/m 미만이므로 **월파 없음**")
    st.markdown(
        f"- γf (TTP가 파도 에너지를 줄이는 정도): {S['gamma_f']}"
        + (f" → 주기가 긴 파도라서 보정 후 {gf:.3f}" if gf > S["gamma_f"] + 1e-9 else "")
        + f"\n- γβ (파도가 비스듬히 올 때 줄어드는 정도): 정면 → {gb:.2f}"
    )

    st.markdown('<div class="hh">여유고에 따른 월파량 <span>(지금 파고·주기에서 여유고만 바꿨을 때)</span></div>', unsafe_allow_html=True)
    rc_grid = np.linspace(rc_lo, rc_hi, 101)
    band = ot.q_band_over_rc(hs, tp, rc_grid, cfg, 1500)
    nz = lambda v: np.where(v > 0, v, np.nan)  # noqa: E731
    y0, y1 = 1e-3, 1e3
    fig_r = go.Figure()
    for lo, hi, g in [(y0, CR["vehicle"], 0), (CR["vehicle"], CR["hinterland"], 1), (CR["hinterland"], y1, 2)]:
        fig_r.add_hrect(y0=lo, y1=hi, fillcolor=GRADE_COLORS[g], opacity=0.12, line_width=0)
        fig_r.add_annotation(x=0.005, xref="paper", y=math.log10(math.sqrt(lo * hi)), yref="y", text=GN[g], showarrow=False,
                             xanchor="left", font=dict(color=GRADE_COLORS[g], size=13), bgcolor="rgba(10,17,28,0.85)")
    fig_r.add_scatter(x=rc_grid, y=nz(band["p95"]), mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig_r.add_scatter(x=rc_grid, y=nz(band["p05"]), mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(56,189,248,0.18)",
                      name="90% 범위 (공식 계수 오차)", hoverinfo="skip")
    fig_r.add_scatter(x=rc_grid, y=nz(band["median"]), mode="lines", line=dict(color=ACCENT, width=2.5), name="중앙값",
                      hovertemplate="여유고 %{x:.2f} m<br>월파량 %{y:.3g} l/s/m<extra></extra>")
    for val, name in [(CR["vehicle"], "차량 기준"), (CR["pedestrian"], "사람 기준"), (CR["house"], "가옥 기준"), (CR["hinterland"], "아무것도 없을 때 기준")]:
        fig_r.add_hline(y=val, line=dict(color="#8896A4", dash="dot", width=1))
        fig_r.add_annotation(x=0.995, xref="paper", y=math.log10(val), yref="y", text=f"{name} {val:g}", showarrow=False, xanchor="right",
                             yanchor="bottom" if name != "차량 기준" else "top", font=dict(color=MUTED, size=11), bgcolor="rgba(10,17,28,0.9)")
    if q > 0:
        fig_r.add_scatter(x=[rc], y=[q], mode="markers", marker=dict(size=13, color=GRADE_COLORS[g_ai], line=dict(color="#fff", width=2)),
                          name="현재 조건", hovertemplate="현재: 여유고 %{x:.2f} m, 월파량 %{y:.3g} l/s/m<extra></extra>")
    fig_r.add_vline(x=rc, line=dict(color=TEXT, dash="dot", width=1))
    fig_r.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="여유고 Rc [m]", gridcolor=GRID, color=MUTED),
        yaxis=dict(title="월파량 q [l/s/m]", type="log", range=[-3, 3], dtick=1, gridcolor=GRID, color=MUTED),
        legend=dict(orientation="h", y=1.08, font=dict(color=MUTED)),
    )
    st.plotly_chart(fig_r, width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="hh">파라미터 <span>(입력으로 계산한 값과 가능한 범위)</span></div>', unsafe_allow_html=True)
    tb_lo, tb_hi = TB["tp"]
    tm_lo, tm_hi = tb_lo / 1.1, tb_hi / 1.1
    Lf = lambda tm: ot.G * tm**2 / (2 * math.pi)  # noqa: E731
    sm_lo, sm_hi = S_LO * 1.21, S_HI * 1.21
    xi = lambda s: (1 / S["cot_alpha"]) / math.sqrt(s)  # noqa: E731
    rows = [
        ("무차원 여유고 Rc/Hm0 (여유고가 파고의 몇 배인지)", f"{rc / hs:.2f}", f"{rc_lo / hs_hi:.2f} ~ {rc_hi / hs_lo:.2f}"),
        ("Tm-1,0 (공식에 쓰는 주기, Tp ÷ 1.1)", f"{d['tm10'][0]:.2f} s", f"{tm_lo:.2f} ~ {tm_hi:.2f} s"),
        ("파장 Lm-1,0 (파도 하나의 길이)", f"{d['l_m10'][0]:.1f} m", f"{Lf(tm_lo):.1f} ~ {Lf(tm_hi):.1f} m"),
        ("파형경사 sm-1,0 (파도의 가파른 정도)", f"{d['s_m10'][0]:.4f}", f"{sm_lo:.4f} ~ {sm_hi:.4f}"),
        ("쇄파대 파라미터 ξm-1,0 (사면에서 파도가 부서지는 형태)", f"{d['xi'][0]:.2f}", f"{xi(sm_hi):.2f} ~ {xi(sm_lo):.2f}"),
        ("조도계수 γf (TTP가 파도 에너지를 줄이는 정도)", f"{gf:.3f}", f"{S['gamma_f']:.3f} ~ {S['gamma_f_max_long']:.3f}"),
        ("Hm0/h (수심에 비해 파도가 얼마나 큰지)", f"{hs / H:.2f}", f"{hs_lo / H:.2f} ~ {hs_hi / H:.2f}"),
        ("정수위 (방파벽 꼭대기 − 여유고)", f"DL{sm['swl']:+.2f} m", f"DL{S['crest_parapet_dl'] - rc_hi:+.2f} ~ DL{S['crest_parapet_dl'] - rc_lo:+.2f} m"),
    ]
    st.table(pd.DataFrame(rows, columns=["파라미터", "현재 값", "범위"]).set_index("파라미터"))

    st.markdown('<div class="hh">전제 조건 <span>(아래 값은 고정)</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="premise"><div class="row">'
        f"<span>TTP <b>{S['ttp_ton']:.0f} t 2층</b> (마루 DL+{S['armour_crest_dl']:.1f} m)</span>"
        f"<span>사면 기울기 <b>1:{S['cot_alpha']}</b></span>"
        f"<span>방파벽 꼭대기 <b>DL+{S['crest_parapet_dl']:.1f} m</b></span>"
        f"<span>수심 <b>{H} m</b></span>"
        f"<span>조도계수 <b>γf {S['gamma_f']}</b></span>"
        f"<span>파도 방향 <b>정면</b></span>"
        "</div></div>",
        unsafe_allow_html=True,
    )
