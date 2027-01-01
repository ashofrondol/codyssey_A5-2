"""2단계: 분류 모델 학습과 SHAP 해석 (Global, Local, Dependence).

실행: uv run python src/steps/analysis_shap.py   (analysis_clustering.py를 먼저 실행해야 한다)
결과: logs/analysis_shap.log, figures/shap_*.png, figures/force_*.html, figures/importance_compare.png,
      artifacts/model.joblib (app.py가 읽는다)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from analysis_clustering import name_personas
from common import (ARTIFACT_DIR, FEATURES, FIG_DIR, KOR, RANDOM_STATE, Tee,
                    force_plot_png, load_artifact, load_data, save_fig,
                    setup_korean_font, waterfall_value_labels)

THRESHOLD = 0.5  # 명세: 연체 예측 확률 0.5 이상 = 거절
PARAM_GRID = {"max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 10, 30]}
DEPENDENCE_TOP = 2  # Summary Plot 상위 변수 개수
BUSINESS_FEATURE = "debt_ratio"  # 비즈니스 의미가 큰 변수 (DSR 같은 대출 규제와 바로 연결)


def train_model(X_train, y_train, features: list[str], tag: str) -> RandomForestClassifier:
    grid = GridSearchCV(
        RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=-1),
        PARAM_GRID, scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE), n_jobs=1)
    grid.fit(X_train[features], y_train)
    print(f"  [{tag}] GridSearchCV 최적 파라미터: {grid.best_params_}, CV AUC {grid.best_score_:.4f}")
    return grid.best_estimator_


def evaluate(model, X_test, y_test, features, tag: str) -> np.ndarray:
    p = model.predict_proba(X_test[features])[:, 1]
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"  [{tag}] 테스트 AUC {roc_auc_score(y_test, p):.4f} | F1 {f1_score(y_test, pred):.4f} | "
          f"Precision {precision_score(y_test, pred):.4f} | Recall {recall_score(y_test, pred):.4f}")
    print(f"  [{tag}] 혼동 행렬(임계값 {THRESHOLD}): TN {tn}, FP {fp}, FN {fn}, TP {tp} "
          f"-> 거절 판정 {fp + tp}명 / {len(pred)}명 ({(fp + tp) / len(pred) * 100:.1f}%)")
    return p


def positive_class(expl: shap.Explanation) -> shap.Explanation:
    """RandomForest의 SHAP은 (고객, 변수, 클래스) 3차원이다. 연체(1) 쪽만 꺼낸다."""
    return expl[:, :, 1] if expl.values.ndim == 3 else expl


def with_korean_names(expl: shap.Explanation) -> shap.Explanation:
    e = shap.Explanation(values=expl.values, base_values=expl.base_values, data=expl.data,
                         feature_names=[KOR[f] for f in FEATURES])
    return e


def global_summary(sv: shap.Explanation, X_exp: pd.DataFrame) -> pd.DataFrame:
    print("\n[4] Global Interpretation: 변수별 평균 |SHAP| 과 방향")
    mean_abs = np.abs(sv.values).mean(axis=0)
    direction = [np.corrcoef(X_exp[f], sv.values[:, i])[0, 1] if X_exp[f].std() > 0 else 0
                 for i, f in enumerate(FEATURES)]
    g = pd.DataFrame({"feature": FEATURES, "kor": [KOR[f] for f in FEATURES],
                      "mean_abs_shap": mean_abs, "corr(value, shap)": direction})
    g = g.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    g["share_%"] = g["mean_abs_shap"] / g["mean_abs_shap"].sum() * 100
    g.index = g.index + 1
    print("  순위  변수                평균|SHAP|  비중    값-SHAP 상관 (+ 이면 값이 클수록 연체 확률↑)")
    for rank, r in g.iterrows():
        print(f"  {rank:>3}   {r['feature']:<18} {r['mean_abs_shap']:9.4f}  {r['share_%']:5.1f}%   {r['corr(value, shap)']:+.3f}")

    ek = with_korean_names(sv)
    plt.figure()
    shap.summary_plot(ek.values, pd.DataFrame(X_exp.values, columns=ek.feature_names), show=False,
                      plot_size=(8, 4.5))
    plt.title("SHAP Summary Plot: 연체 확률에 대한 변수별 영향 (테스트 고객 2,000명)")
    plt.xlabel("SHAP 값 (연체 확률을 얼마나 올렸나(+) / 내렸나(-))")
    save_fig(plt.gcf(), "shap_summary.png")

    plt.figure()
    shap.summary_plot(ek.values, pd.DataFrame(X_exp.values, columns=ek.feature_names),
                      plot_type="bar", show=False, plot_size=(7, 3.8), color="#2e86ab")
    plt.title("변수 중요도: 평균 |SHAP| (연체 확률 단위)")
    plt.xlabel("평균 |SHAP 값|")
    save_fig(plt.gcf(), "shap_importance_bar.png")
    return g


def pick_cases(df_test: pd.DataFrame, p: np.ndarray, clus: dict) -> dict[str, int]:
    """군집 중심에 가장 가까운 고객을 '그 페르소나의 대표'로 고른다."""
    print("\n[5] Local 사례 선정 (군집 대표 고객 = 테스트 데이터에서 군집 중심과 가장 가까운 고객)")
    names, km, scaler = clus["names"], clus["kmeans"], clus["scaler"]
    Xs = scaler.transform(df_test[FEATURES])
    dist = np.linalg.norm(Xs - km.cluster_centers_[df_test["cluster"].values], axis=1)
    d = df_test.assign(p=p, dist=dist)
    rate = d.groupby("cluster")["p"].mean()
    risky = rate.idxmax()
    safe = rate.idxmin()
    print("  군집별 평균 예측 연체 확률:", {f"{c}:{names[c]}": round(v, 3) for c, v in rate.items()})

    cases = {}
    for c in sorted(names):
        i = d[d.cluster == c]["dist"].idxmin()
        cases[f"rep_{c}"] = i
    rej = d[(d.cluster == risky) & (d.p >= THRESHOLD)]["dist"].idxmin()
    app = d[(d.cluster == safe) & (d.p < THRESHOLD)]["dist"].idxmin()
    cases["reject"] = rej
    cases["approve"] = app
    print(f"  거절 케이스: '{names[risky]}' 군집에서 예측 확률 {THRESHOLD} 이상인 고객 중 중심에 가장 가까운 고객")
    print(f"  승인 케이스: '{names[safe]}' 군집에서 예측 확률 {THRESHOLD} 미만인 고객 중 중심에 가장 가까운 고객")
    cols = FEATURES + ["credit_score", "is_overdue", "cluster", "p", "dist"]
    show = d.loc[list(cases.values()), cols].copy()
    show.insert(0, "case", list(cases.keys()))
    with pd.option_context("display.width", 220):
        print("  " + show.round(3).to_string().replace("\n", "\n  "))
    return cases


def explain_case(sv: shap.Explanation, X_exp: pd.DataFrame, pos: int, title: str, fname: str,
                 html: str | None = None) -> None:
    e = with_korean_names(sv)[pos]
    raw = X_exp.iloc[pos]
    base = float(e.base_values)
    total = base + e.values.sum()
    print(f"\n  {title}")
    print(f"    기준값(평균 예측) {base:.4f} + SHAP 합 {e.values.sum():+.4f} = 예측 연체 확률 {total:.4f}")
    order = np.argsort(-np.abs(e.values))
    for j in order:
        f = FEATURES[j]
        print(f"    {f:<18} 값 {raw[f]:>8g}   SHAP {e.values[j]:+.4f}")
    plt.figure()
    shap.plots.waterfall(e, max_display=7, show=False)
    waterfall_value_labels(plt.gcf(), e.feature_names, e.values)
    plt.title(f"{title}\n예측 연체 확률 {total:.1%} (기준값 {base:.1%})", fontsize=10)
    save_fig(plt.gcf(), fname)
    if html:
        fp = shap.force_plot(base, e.values, raw.values, feature_names=e.feature_names)
        shap.save_html(str(FIG_DIR / html), fp)
        print(f"  Force Plot 저장: figures/{html}")
        save_fig(force_plot_png(base, e.values, raw.values, e.feature_names), html.replace(".html", ".png"))


def dependence(sv: shap.Explanation, X_exp: pd.DataFrame, gtable: pd.DataFrame) -> None:
    top = list(gtable["feature"][:DEPENDENCE_TOP])
    chosen = top + ([BUSINESS_FEATURE] if BUSINESS_FEATURE not in top else [])
    print(f"\n[6] Dependence Plot 변수: Summary 상위 {DEPENDENCE_TOP}개 {top} + 비즈니스 변수 '{BUSINESS_FEATURE}'")
    Xk = pd.DataFrame(X_exp.values, columns=[KOR[f] for f in FEATURES])
    for f in chosen:
        j = FEATURES.index(f)
        plt.figure()
        shap.dependence_plot(KOR[f], sv.values, Xk, interaction_index="auto", show=False)
        ax = plt.gca()
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_ylabel(f"{KOR[f]}의 SHAP 값 (연체 확률 변화)")
        ax.set_title(f"SHAP Dependence Plot: {KOR[f]}")
        save_fig(plt.gcf(), f"shap_dependence_{f}.png")

        x, s = X_exp[f].values, sv.values[:, j]
        if f == "overdue_count_6m":
            bins = pd.Series(x).astype(int).clip(upper=3).map(lambda v: f"{v}회" if v < 3 else "3회 이상")
        elif f == "annual_income":
            bins = pd.cut(x, [0, 2000, 3000, 4000, 5000, 6000, 7000, 99999])
        elif f == "debt_ratio":
            bins = pd.cut(x, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            bins = pd.qcut(x, 5, duplicates="drop")
        t = pd.DataFrame({"구간": bins, "shap": s}).groupby("구간", observed=True)["shap"].agg(["count", "mean", "min", "max"])
        print(f"  {f}: 구간별 SHAP 평균 (연체 확률 변화량)")
        print("    " + t.round(4).to_string().replace("\n", "\n    "))
        # SHAP이 +/-로 바뀌는 지점 (평균 SHAP이 0을 지나는 구간)
        print(f"    상관(값, SHAP) {np.corrcoef(x, s)[0, 1]:+.3f}")


def cluster_shap(sv: shap.Explanation, df_test: pd.DataFrame, names: dict, p: np.ndarray) -> None:
    print("\n[7] 군집(페르소나)별 평균 SHAP: '이 무리는 어떤 이유로 위험/안전하게 보이나'")
    m = pd.DataFrame(sv.values, columns=FEATURES, index=df_test.index)
    m["cluster"] = df_test["cluster"].values
    t = m.groupby("cluster")[FEATURES].mean()
    t["예측확률평균"] = pd.Series(p, index=df_test.index).groupby(df_test["cluster"]).mean()
    t["거절비율%"] = (pd.Series(p >= THRESHOLD, index=df_test.index).groupby(df_test["cluster"]).mean() * 100)
    t["실제연체율%"] = df_test.groupby("cluster")["is_overdue"].mean() * 100
    t.index = [f"{c}:{names[c]}" for c in t.index]
    with pd.option_context("display.width", 220):
        print("  " + t.round(3).to_string().replace("\n", "\n  "))

    fig, ax = plt.subplots(figsize=(9, 3.2))
    v = t[FEATURES].values
    lim = np.abs(v).max()
    im = ax.imshow(v, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), [KOR[f] for f in FEATURES], rotation=20, ha="right")
    ax.set_yticks(range(len(t)), t.index)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v[i, j]) > lim * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="평균 SHAP (빨강 = 연체 확률 올림)")
    ax.set_title("페르소나별 평균 SHAP: 군집마다 예측을 움직인 이유")
    save_fig(fig, "shap_cluster_mean.png")


def leakage_check(X_train, y_train, X_test, y_test) -> None:
    print("\n[8] 참고 실험: 입력에 credit_score를 넣으면? (넣지 않은 이유 확인)")
    feats = FEATURES + ["credit_score"]
    m = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=-1).fit(X_train[feats], y_train)
    evaluate(m, X_test, y_test, feats, "credit_score 포함")
    sv = positive_class(shap.TreeExplainer(m)(X_test[feats]))
    imp = pd.Series(np.abs(sv.values).mean(axis=0), index=feats).sort_values(ascending=False)
    share = imp / imp.sum() * 100
    print("  평균 |SHAP| 비중:", {k: f"{v:.1f}%" for k, v in share.round(1).items()})
    print("  -> credit_score 하나가 설명을 거의 다 가져간다. is_overdue가 credit_score 하위 15%로 정해지므로,")
    print("     '점수가 낮아서 거절'이라는 순환 설명이 되고 고객에게 실제로 무엇을 바꾸라고 말할 수 없다.")


def importance_compare(model, X_test, y_test, gtable: pd.DataFrame) -> None:
    """트리 기본 중요도(MDI), Permutation Importance, 평균 |SHAP| 세 가지를 같은 비중(%)으로 나란히 비교."""
    print("\n[9] 중요도 세 가지 비교: 트리 기본 중요도(MDI) vs Permutation vs SHAP")
    mdi = pd.Series(model.feature_importances_, index=FEATURES)
    perm = permutation_importance(model, X_test[FEATURES], y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    perm_drop = pd.Series(perm.importances_mean, index=FEATURES)
    shap_abs = gtable.set_index("feature")["mean_abs_shap"].reindex(FEATURES)
    t = pd.DataFrame({
        "MDI %": mdi / mdi.sum() * 100,
        "Permutation AUC 하락": perm_drop,
        "Permutation %": perm_drop.clip(lower=0) / perm_drop.clip(lower=0).sum() * 100,
        "SHAP %": shap_abs / shap_abs.sum() * 100,
    }).sort_values("SHAP %", ascending=False)
    t.index = [KOR[f] for f in t.index]
    print("  " + t.round({"MDI %": 1, "Permutation AUC 하락": 4, "Permutation %": 1, "SHAP %": 1})
          .to_string().replace("\n", "\n  "))
    noise = [KOR[f] for f in ["age", "spending_score", "credit_card_count"]]
    print(f"  생성 규칙에 없는 3개(나이·소비 점수·카드 수) 합: MDI {t.loc[noise, 'MDI %'].sum():.1f}%, "
          f"Permutation {t.loc[noise, 'Permutation %'].sum():.1f}%, SHAP {t.loc[noise, 'SHAP %'].sum():.1f}%")
    print("  -> MDI는 학습 데이터에서 '나눌 때 불순도가 줄어든 양'을 더한 값이라, 값의 종류가 많은 연속 변수가")
    print("     우연히 나눠지는 것까지 점수를 받는다. Permutation과 SHAP은 테스트 고객의 예측 변화로 재서 0에 가깝다.")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(t))
    labels = {"MDI %": "트리 기본 중요도 (MDI)", "Permutation %": "Permutation (AUC 하락)", "SHAP %": "평균 |SHAP|"}
    for i, (col, color) in enumerate([("MDI %", "#edae49"), ("Permutation %", "#66a182"), ("SHAP %", "#2e86ab")]):
        bars = ax.barh(y + (i - 1) * 0.27, t[col], height=0.26, color=color, label=labels[col])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.set_xlabel("중요도 비중 (%)")
    ax.set_title("같은 모델, 다른 중요도: 세 방법의 비중 비교 (테스트 2,000명)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    save_fig(fig, "importance_compare.png")


def main() -> None:
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    clus = load_artifact("clustering.joblib")
    tee = Tee("analysis_shap")
    start = time.time()
    setup_korean_font()
    print(f"버전: shap {shap.__version__}, scikit-learn {sklearn.__version__}, numpy {np.__version__}")
    clus["names"] = name_personas(clus["profile"])  # 이름 규칙은 analysis_clustering.py 한 곳에서 관리
    df["cluster"] = clus["labels"]

    print("\n[1] 분류 문제 설정")
    print(f"  입력 {len(FEATURES)}개: {FEATURES} (credit_score는 넣지 않음, [8] 참고)")
    print(f"  타겟: is_overdue (1 = 연체). 전체 연체율 {df.is_overdue.mean() * 100:.2f}%")
    train, test = train_test_split(df, test_size=0.2, stratify=df["is_overdue"], random_state=RANDOM_STATE)
    print(f"  학습 {len(train):,}명 / 테스트 {len(test):,}명 (층화 분할, 연체율 {train.is_overdue.mean() * 100:.2f}% / {test.is_overdue.mean() * 100:.2f}%)")

    print("\n[2] Random Forest 학습 (class_weight='balanced', GridSearchCV 5-fold, 기준 AUC)")
    model = train_model(train, train["is_overdue"], FEATURES, "본 모델")
    p = evaluate(model, test, test["is_overdue"], FEATURES, "본 모델")

    print("\n[3] SHAP TreeExplainer 계산 (테스트 고객 2,000명 전부, 명세 권장 1,000~2,000건)")
    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    X_exp = test[FEATURES]
    sv = positive_class(explainer(X_exp))
    print(f"  계산 시간 {time.time() - t0:.1f}초, SHAP 배열 모양 {sv.values.shape}")
    base = float(np.ravel(sv.base_values)[0])
    recon = sv.base_values + sv.values.sum(axis=1)
    print(f"  기준값(expected value) = 학습 데이터의 평균 예측 연체 확률 {base:.4f}")
    print("  (class_weight='balanced'가 연체 1명에 정상 약 7.3명 몫의 무게를 줘서, 무게를 반영한 평균이 0.5 근처가 된다)")
    print(f"  덧셈 검산: max |기준값 + SHAP 합 - predict_proba| = {np.abs(recon - p).max():.2e}")

    gtable = global_summary(sv, X_exp)
    cases = pick_cases(test, p, clus)
    pos = {k: test.index.get_loc(v) for k, v in cases.items()}
    names = clus["names"]
    explain_case(sv, X_exp, pos["reject"], f"거절 케이스 (고객 #{cases['reject']}, 군집 '{names[test.loc[cases['reject'], 'cluster']]}' 대표)",
                 "shap_waterfall_reject.png", html="force_reject.html")
    explain_case(sv, X_exp, pos["approve"], f"승인 케이스 (고객 #{cases['approve']}, 군집 '{names[test.loc[cases['approve'], 'cluster']]}' 대표)",
                 "shap_waterfall_approve.png", html="force_approve.html")
    print("\n  군집 대표 고객 4명 (중심에 가장 가까운 고객, 예측 확률과 상관없이)")
    for c in sorted(names):
        k = f"rep_{c}"
        explain_case(sv, X_exp, pos[k], f"군집 {c} '{names[c]}' 대표 (고객 #{cases[k]})",
                     f"shap_waterfall_cluster{c}.png")

    dependence(sv, X_exp, gtable)
    cluster_shap(sv, test, names, p)
    leakage_check(train, train["is_overdue"], test, test["is_overdue"])
    importance_compare(model, test, test["is_overdue"], gtable)

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": THRESHOLD, "base_value": base,
                 "cases": {"reject": int(cases["reject"]), "approve": int(cases["approve"])}},
                ARTIFACT_DIR / "model.joblib")
    print("\n  저장: artifacts/model.joblib")
    print(f"\n완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
