"""보너스 1: 고객 정보를 넣으면 연체(거절) 확률과 SHAP 설명을 보여 주는 Streamlit 대시보드.

실행: uv run streamlit run src/app.py
(먼저 analysis_clustering.py, analysis_shap.py를 실행해 artifacts/의 모델을 만들어 둔다)
"""
from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from common import ARTIFACT_DIR, FEATURES, KOR, setup_korean_font, tidy_text, waterfall_value_labels

st.set_page_config(page_title="대출 판정 설명 대시보드", layout="wide")
setup_korean_font()


@st.cache_resource
def load_artifacts():
    model_path, clus_path = ARTIFACT_DIR / "model.joblib", ARTIFACT_DIR / "clustering.joblib"
    if not (model_path.exists() and clus_path.exists()):
        return None
    m, c = joblib.load(model_path), joblib.load(clus_path)
    return m, c, shap.TreeExplainer(m["model"])


arts = load_artifacts()
st.title("대출 판정 설명 대시보드")
st.caption("Random Forest가 예측한 연체 확률과, 그 확률을 만든 이유(SHAP)를 보여 줍니다. "
           "연체 확률 0.5 이상이면 거절로 판정합니다.")
if arts is None:
    st.error("모델 파일이 없습니다. `uv run python src/steps/analysis_clustering.py`와 "
             "`uv run python src/steps/analysis_shap.py`를 먼저 실행하세요.")
    st.stop()
m, clus, explainer = arts
model, threshold = m["model"], m["threshold"]

st.sidebar.header("고객 정보 입력")
x = {
    "age": st.sidebar.slider(KOR["age"], 20, 69, 40),
    "annual_income": st.sidebar.number_input(KOR["annual_income"], 1500, 15000, 5000, step=100),
    "spending_score": st.sidebar.slider(KOR["spending_score"], 1, 99, 50),
    "debt_ratio": st.sidebar.slider(KOR["debt_ratio"], 0.0, 1.0, 0.5, step=0.01),
    "credit_card_count": st.sidebar.slider(KOR["credit_card_count"], 1, 9, 5),
    "overdue_count_6m": st.sidebar.slider(KOR["overdue_count_6m"], 0, 6, 0),
}
X = pd.DataFrame([x], columns=FEATURES)

prob = float(model.predict_proba(X)[0, 1])
expl = explainer(X)
vals = expl.values[0, :, 1] if expl.values.ndim == 3 else expl.values[0]
base = float(np.ravel(expl.base_values[0])[-1]) if expl.values.ndim == 3 else float(expl.base_values[0])
cluster = int(clus["kmeans"].predict(clus["scaler"].transform(X))[0])
persona = clus["names"][cluster]

c1, c2, c3 = st.columns(3)
c1.metric("연체 예측 확률", f"{prob:.1%}")
c2.metric("판정", "거절 (고위험)" if prob >= threshold else "승인 (저위험)")
c3.metric("가까운 페르소나", f"군집 {cluster}: {persona}")

st.subheader("왜 이런 판정인가?")
order = np.argsort(-np.abs(vals))
lines = []
for j in order[:3]:
    f = FEATURES[j]
    word = "올렸습니다" if vals[j] > 0 else "내렸습니다"
    lines.append(f"- **{KOR[f]} = {x[f]:g}** 이(가) 연체 확률을 **{abs(vals[j]) * 100:.1f}%p {word}**.")
st.markdown(f"모델의 출발점(기준값)은 **{base:.1%}** 입니다. 연체 고객에게 더 큰 무게를 주고 학습해서(class_weight) "
            f"평균이 약 50%로 맞춰져 있습니다. 이 고객은 아래 이유로 **{prob:.1%}** 가 되었습니다.\n\n"
            + "\n".join(lines))

e = shap.Explanation(values=vals, base_values=base, data=X.values[0], feature_names=[KOR[f] for f in FEATURES])
plt.figure()
shap.plots.waterfall(e, max_display=7, show=False)
waterfall_value_labels(plt.gcf(), e.feature_names, vals)
tidy_text(plt.gcf())
st.pyplot(plt.gcf(), clear_figure=True)

with st.expander("SHAP 값 표"):
    st.dataframe(pd.DataFrame({"변수": [KOR[f] for f in FEATURES], "입력값": [x[f] for f in FEATURES],
                               "SHAP (연체 확률 변화)": np.round(vals, 4)}).iloc[order], hide_index=True)
st.caption("주의: 나이, 소비 점수, 신용카드 수는 데이터 생성 규칙상 연체와 관계가 없어 SHAP이 0에 가깝게 나옵니다.")
