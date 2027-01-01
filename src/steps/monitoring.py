"""3단계: 운영 모니터링 시뮬레이션. 데이터 분포가 바뀌면(드리프트) 어떤 지표가 경보를 울리고, 재학습이 효과가 있는가?

실행: uv run python src/steps/monitoring.py   (analysis_shap.py를 먼저 실행해야 한다)
결과: logs/monitoring.log, figures/monitoring_psi.png, figures/monitoring_metrics.png

생각 실험: 모델을 배포한 뒤 한 달마다 신청 고객 2,000명이 들어온다. data_gen.py와 같은 생성 규칙으로
'다음 달 고객'을 만들되, 시나리오마다 분포나 규칙을 바꿔 본다. 정답(연체 여부)은 실제로는 6개월 뒤에야
알 수 있지만, 시뮬레이션이라 미리 만들 수 있다.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import (FEATURES, KOR, RANDOM_STATE, Tee, load_artifact, load_data,
                    save_fig, setup_korean_font)

MONTH_N = 2000  # 한 달 신청 고객 수 (테스트 세트와 같은 크기)
TOP3 = ["annual_income", "overdue_count_6m", "debt_ratio"]

# 경보 규칙 (docs/04_operations_and_bonus.md '운영 모니터링' 절과 같은 값)
PSI_WATCH, PSI_ALARM = 0.10, 0.25  # 금융권에서 흔히 쓰는 PSI 기준
REJECT_GAP = 5.0  # 거절 비율이 기준보다 5%p 넘게 바뀌면 경보
AUC_DROP = 0.03  # 정답이 들어온 뒤 AUC가 0.03 넘게 떨어지면 재학습
SHAP_GAP = 10.0  # 변수의 SHAP 비중이 10%p 넘게 바뀌면 설명 점검

# 시나리오: data_gen.py의 숫자를 바꾼 것
SCENARIOS = {
    "A 평소 (변화 없음)": dict(),
    "B 경기 침체 (소득↓, 연체↑)": dict(income_mean=4300, overdue_lam=0.8),
    "C 규칙 변화 (부채의 무게 2배)": dict(debt_w=200, keep_rate=True),
    "D 청년 고객 유입 (나이↓)": dict(age_low=20, age_high=35),
}


def generate(n: int, seed: int, threshold: float, income_mean=5000, overdue_lam=0.5, debt_w=100,
             age_low=20, age_high=70, keep_rate=False) -> pd.DataFrame:
    """data_gen.py와 같은 규칙. 숫자만 바꿀 수 있게 했다."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(age_low, age_high, n),
        "annual_income": np.maximum(rng.normal(income_mean, 2000, n).round(0), 1500),
        "spending_score": rng.integers(1, 100, n),
        "debt_ratio": rng.uniform(0, 1, n).round(2),
        "credit_card_count": rng.integers(1, 10, n),
        "overdue_count_6m": rng.poisson(overdue_lam, n),
    })
    score = (300 + df.annual_income / 100 * 3 - df.overdue_count_6m * 50 - df.debt_ratio * debt_w
             + rng.normal(0, 30, n)).clip(0, 1000).round(0)
    # 연체 기준 점수: 원래 데이터의 하위 15% 점수를 그대로 쓴다(경기 침체면 연체가 실제로 늘어난다).
    # 규칙 변화(C)는 연체율을 같게 두고 '누가 연체하나'만 바꾸려고 새 데이터의 하위 15%를 쓴다.
    t = np.quantile(score, 0.15) if keep_rate else threshold
    df["is_overdue"] = ((score < t) & (rng.random(n) > 0.2)).astype(int)
    return df


def psi(base: np.ndarray, new: np.ndarray) -> float:
    """PSI(Population Stability Index): 기준 분포를 10칸으로 나누고 칸별 비율 차이를 더한다."""
    edges = np.unique(np.quantile(base, np.linspace(0, 1, 11))[1:-1])
    b = np.bincount(np.digitize(base, edges), minlength=len(edges) + 1) / len(base)
    n = np.bincount(np.digitize(new, edges), minlength=len(edges) + 1) / len(new)
    b, n = np.clip(b, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - b) * np.log(n / b)))


def level(v: float) -> str:
    return "경보" if v >= PSI_ALARM else ("주의" if v >= PSI_WATCH else "안정")


def shap_share(explainer, X: pd.DataFrame) -> pd.Series:
    sv = explainer(X[FEATURES]).values
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    s = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)
    return s / s.sum() * 100


def main() -> None:
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    m = load_artifact("model.joblib")
    tee = Tee("monitoring")
    start = time.time()
    setup_korean_font()
    model, thr = m["model"], m["threshold"]
    explainer = shap.TreeExplainer(model)
    train, test = train_test_split(df, test_size=0.2, stratify=df["is_overdue"], random_state=RANDOM_STATE)
    score_t = float(df["credit_score"].quantile(0.15))

    print("[1] 기준: 입력 변수 PSI는 학습 고객 8,000명, 예측 확률 PSI는 테스트 고객 2,000명과 비교")
    print("  (학습 고객의 예측은 모델이 이미 본 고객이라 실제보다 확신이 강하다. 새 고객과 비교할 기준은 처음 보는 테스트 고객이 공정하다)")
    p_test = model.predict_proba(test[FEATURES])[:, 1]
    base_reject = (p_test >= thr).mean() * 100
    base_auc = roc_auc_score(test["is_overdue"], p_test)
    base_shap = shap_share(explainer, test)
    print(f"  테스트 기준: 거절 비율 {base_reject:.1f}%, AUC {base_auc:.4f}, 실제 연체율 {test.is_overdue.mean() * 100:.1f}%")
    print(f"  연체 기준 점수(원래 데이터 하위 15%): {score_t:.0f}점")
    print(f"  경보 규칙: PSI {PSI_WATCH} 이상 주의, {PSI_ALARM} 이상 경보 | 거절 비율 ±{REJECT_GAP}%p | "
          f"AUC -{AUC_DROP} | SHAP 비중 ±{SHAP_GAP}%p\n")

    print("[2] 시나리오별 다음 달 고객 2,000명")
    rows, psi_tbl = [], {}
    for i, (name, kw) in enumerate(SCENARIOS.items()):
        new = generate(MONTH_N, seed=100 + i, threshold=score_t, **kw)
        p_new = model.predict_proba(new[FEATURES])[:, 1]
        feat_psi = {f: psi(train[f].to_numpy(), new[f].to_numpy()) for f in FEATURES}
        pred_psi = psi(p_test, p_new)
        psi_tbl[name] = {**{KOR[f]: v for f, v in feat_psi.items()}, "예측 확률": pred_psi}
        ks = {f: ks_2samp(train[f], new[f]) for f in TOP3}
        reject = (p_new >= thr).mean() * 100
        auc = roc_auc_score(new["is_overdue"], p_new)
        sh = shap_share(explainer, new)
        sh_gap = (sh - base_shap).abs()
        alarms = [f"{KOR[f]} PSI {v:.2f}" for f, v in feat_psi.items() if v >= PSI_ALARM]
        if pred_psi >= PSI_ALARM:
            alarms.append(f"예측 확률 PSI {pred_psi:.2f}")
        if abs(reject - base_reject) > REJECT_GAP:
            alarms.append(f"거절 비율 {reject - base_reject:+.1f}%p")
        if base_auc - auc > AUC_DROP:
            alarms.append(f"AUC {auc - base_auc:+.3f} (6개월 뒤)")
        if sh_gap.max() > SHAP_GAP:
            alarms.append(f"SHAP 비중 {KOR[sh_gap.idxmax()]} {sh[sh_gap.idxmax()] - base_shap[sh_gap.idxmax()]:+.1f}%p")
        print(f"\n  ■ {name}")
        print("    PSI: " + ", ".join(f"{KOR[f]} {v:.3f}({level(v)})" for f, v in feat_psi.items())
              + f", 예측 확률 {pred_psi:.3f}({level(pred_psi)})")
        print("    KS 검정(상위 3변수): " + ", ".join(f"{KOR[f]} D={r.statistic:.3f} p={r.pvalue:.1e}" for f, r in ks.items()))
        print(f"    예측 평균 {p_new.mean():.3f}, 거절 비율 {reject:.1f}% ({reject - base_reject:+.1f}%p), "
              f"실제 연체율 {new.is_overdue.mean() * 100:.1f}%, AUC {auc:.4f} ({auc - base_auc:+.4f})")
        print("    SHAP 비중: " + ", ".join(f"{KOR[f]} {sh[f]:.1f}%({sh[f] - base_shap[f]:+.1f})" for f in TOP3))
        print("    판정: " + ("경보 -> " + "; ".join(alarms) if alarms else "이상 없음"))
        rows.append({"시나리오": name, "최대 변수 PSI": max(feat_psi.values()), "예측 PSI": pred_psi,
                     "거절%": reject, "실제 연체%": new.is_overdue.mean() * 100, "AUC": auc, "경보": len(alarms)})

    summary = pd.DataFrame(rows).set_index("시나리오")
    print("\n[3] 요약")
    fmt = {"최대 변수 PSI": "{:.3f}".format, "예측 PSI": "{:.3f}".format, "거절%": "{:.1f}".format,
           "실제 연체%": "{:.1f}".format, "AUC": "{:.4f}".format}  # [2]와 같은 반올림 방식(문자열 서식)으로 맞춘다
    print("  " + summary.to_string(formatters=fmt).replace("\n", "\n  "))

    print("\n[4] 재학습하면 나아지나? (B: 경보가 울린 분포 변화, C: 경보 없이 규칙만 바뀐 경우)")
    print("  새 환경의 정답 데이터 8,000명으로 같은 하이퍼파라미터로 다시 학습하고, 같은 달 고객 2,000명으로 비교한다.")
    params = model.get_params()
    retrain_rows = []
    for i, name in enumerate(SCENARIOS):
        if name[0] not in "BC":
            continue
        kw = SCENARIOS[name]
        new_train = generate(8000, seed=200 + i, threshold=score_t, **kw)
        new_eval = generate(MONTH_N, seed=100 + i, threshold=score_t, **kw)
        m2 = RandomForestClassifier(**params).fit(new_train[FEATURES], new_train["is_overdue"])
        p_old = model.predict_proba(new_eval[FEATURES])[:, 1]
        p_new = m2.predict_proba(new_eval[FEATURES])[:, 1]
        auc_old, auc_new = roc_auc_score(new_eval.is_overdue, p_old), roc_auc_score(new_eval.is_overdue, p_new)
        sh2 = shap_share(shap.TreeExplainer(m2), new_eval)
        print(f"  {name}: AUC 기존 모델 {auc_old:.4f} -> 재학습 {auc_new:.4f} ({auc_new - auc_old:+.4f}), "
              f"거절 비율 {(p_old >= thr).mean() * 100:.1f}% -> {(p_new >= thr).mean() * 100:.1f}% "
              f"(실제 연체율 {new_eval.is_overdue.mean() * 100:.1f}%)")
        print("    재학습 모델 SHAP 비중: " + ", ".join(f"{KOR[f]} {sh2[f]:.1f}%" for f in TOP3))
        retrain_rows.append((name, auc_old, auc_new))

    # 그림 1: 시나리오 x 변수 PSI
    pt = pd.DataFrame(psi_tbl)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(pt))
    colors = ["#5c5c5c", "#d1495b", "#edae49", "#2e86ab"]
    ymax = 0.4  # 0.1, 0.25 기준선이 보이게 축을 자르고, 넘는 막대는 숫자로 표시
    for j, (name, color) in enumerate(zip(pt.columns, colors)):
        xs = x + (j - 1.5) * 0.2
        ax.bar(xs, pt[name].clip(upper=ymax), width=0.19, color=color, label=name)
        for xi, v in zip(xs, pt[name]):
            if v > ymax:
                ax.text(xi, ymax * 0.97, f"{v:.2f}↑", ha="center", va="top", fontsize=8, color="white",
                        rotation=90, fontweight="bold")
    ax.set_ylim(0, ymax)
    ax.axhline(PSI_WATCH, color="gray", ls=":", lw=1)
    ax.axhline(PSI_ALARM, color="#d1495b", ls="--", lw=1)
    ax.text(-0.45, PSI_WATCH, "주의 0.10", va="bottom", ha="left", fontsize=8, color="gray")
    ax.text(-0.45, PSI_ALARM, "경보 0.25", va="bottom", ha="left", fontsize=8, color="#d1495b")
    ax.set_xticks(x, pt.index, fontsize=9)
    ax.set_ylabel("PSI (학습 데이터 대비, 0.4에서 자름)")
    ax.set_title("드리프트 시나리오별 PSI: 어떤 변수의 분포가 바뀌었나")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "monitoring_psi.png")

    # 그림 2: 거절 비율과 AUC (기준선 포함)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    short = [s.split(" (")[0].replace(" ", "\n", 1) for s in summary.index]
    axes[0].bar(short, summary["거절%"], color=colors)
    axes[0].bar(short, summary["실제 연체%"], color="none", edgecolor="black", hatch="//", label="실제 연체율")
    axes[0].axhline(base_reject, color="gray", ls="--", lw=1, label=f"기준 거절 비율 {base_reject:.1f}%")
    axes[0].set_ylabel("%")
    axes[0].set_title("거절 비율 (막대)과 실제 연체율 (빗금)")
    axes[0].legend(fontsize=8)
    axes[1].bar(short, summary["AUC"], color=colors)
    axes[1].axhline(base_auc - AUC_DROP, color="#d1495b", ls="--", lw=1, label=f"재학습 기준 {base_auc - AUC_DROP:.3f}")
    for name, a_old, a_new in retrain_rows:
        k = short[list(summary.index).index(name)]
        axes[1].scatter([k], [a_new], marker="*", s=150, color="black", zorder=3)
    axes[1].scatter([], [], marker="*", s=100, color="black", label="재학습 후")
    axes[1].set_ylim(0.8, 1.0)
    axes[1].set_title("AUC (6개월 뒤 정답이 들어오면 계산)")
    axes[1].legend(fontsize=8, loc="lower left")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "monitoring_metrics.png")
    print(f"\n완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
