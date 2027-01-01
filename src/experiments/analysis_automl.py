"""추가 수행: AutoML 방식을 이 과제의 제약(scikit-learn 내장 모델 + SHAP) 안에서 적용해 본다.

[1] 모델 선택 자동화: TreeExplainer가 되는 트리 모델 5종을 RandomizedSearchCV로 같은 횟수씩 탐색한다.
[2] 설명은 그대로인가: 자동으로 고른 모델들의 SHAP이 본 분석(Random Forest)과 같은 이유를 말하는지 본다.
[3] 군집 선택 자동화: 스케일러 × 알고리즘 × K를 모두 돌려 지표로 순위를 매긴다.
[4] 지표가 고른 군집을 믿어도 되나: 변수끼리의 관계를 섞어서 없앤 데이터도 같은 점수를 받는지 확인한다.

실행: uv run python src/experiments/analysis_automl.py   (analysis_clustering.py와 analysis_shap.py를 먼저 실행해야 한다)
결과: logs/analysis_automl.log, figures/automl_shap_agreement.png, figures/automl_cluster_scores.png
"""
from __future__ import annotations

import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import FEATURES, KOR, RANDOM_STATE, Tee, load_artifact, load_data, save_fig, setup_korean_font

N_ITER = 15          # 모델 종류마다 시도할 설정 수
SAMPLE = 3000        # 군집 지표를 잴 고객 수 (Silhouette은 고객 쌍마다 거리를 재서 느리다)
K_RANGE = range(2, 9)
N_SHUFFLE = 20       # 관계를 섞은 데이터를 만드는 횟수

SEARCH = {
    "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                      {"n_estimators": randint(100, 301), "max_depth": [4, 6, 8, 12, None],
                       "min_samples_leaf": randint(1, 61), "max_features": uniform(0.2, 0.8)}),
    "Extra Trees": (ExtraTreesClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                    {"n_estimators": randint(100, 301), "max_depth": [4, 6, 8, 12, None],
                     "min_samples_leaf": randint(1, 61), "max_features": uniform(0.2, 0.8)}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE),
                          {"n_estimators": randint(50, 301), "learning_rate": loguniform(0.02, 0.3),
                           "max_depth": randint(1, 5), "subsample": uniform(0.5, 0.5)}),
    "Hist Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                                              random_state=RANDOM_STATE),
                               {"max_iter": randint(50, 301), "learning_rate": loguniform(0.02, 0.3),
                                "max_leaf_nodes": randint(3, 32), "l2_regularization": loguniform(1e-3, 10)}),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                      {"max_depth": randint(2, 13), "min_samples_leaf": randint(1, 101)}),
}


def search_models(train: pd.DataFrame, test: pd.DataFrame, now) -> tuple[pd.DataFrame, dict]:
    print(f"[1] 트리 모델 자동 탐색 (RandomizedSearchCV, 모델마다 설정 {N_ITER}개, 5-fold CV AUC, 학습 고객에서만)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, models = [], {"본 분석의 Random Forest": now}
    for name, (est, space) in SEARCH.items():
        s = RandomizedSearchCV(est, space, n_iter=N_ITER, scoring="roc_auc", cv=cv, n_jobs=-1,
                               random_state=RANDOM_STATE).fit(train[FEATURES], train["is_overdue"])
        models[name] = s.best_estimator_
        i = s.best_index_
        rows.append({"모델": name, "CV AUC": s.best_score_, "fold 표준편차": s.cv_results_["std_test_score"][i],
                     "테스트 AUC": roc_auc_score(test["is_overdue"], s.predict_proba(test[FEATURES])[:, 1]),
                     "설정": {k: round(float(v), 3) if isinstance(v, float) else v for k, v in s.best_params_.items()}})
    res = pd.DataFrame(rows).sort_values("CV AUC", ascending=False).reset_index(drop=True)
    for r in res.to_dict("records"):
        print(f"  {r['모델']:<24} CV {r['CV AUC']:.4f} ± {r['fold 표준편차']:.4f} | 테스트 {r['테스트 AUC']:.4f} | {r['설정']}")
    folds_now = cross_val_score(now, train[FEATURES], train["is_overdue"], cv=cv, scoring="roc_auc")
    cv_now = folds_now.mean()
    print(f"  {'본 분석의 Random Forest':<20} CV {cv_now:.4f} (GridSearchCV로 고른 설정) | "
          f"테스트 {roc_auc_score(test['is_overdue'], now.predict_proba(test[FEATURES])[:, 1]):.4f}")
    print(f"  CV로 고르면: {res['모델'][0]}. 테스트 점수는 보고용이고 고르는 데 쓰지 않는다.")
    d = cross_val_score(models[res["모델"][0]], train[FEATURES], train["is_overdue"], cv=cv, scoring="roc_auc") - folds_now
    print(f"  같은 fold끼리의 차이 ({res['모델'][0]} - 본 분석): {', '.join(f'{v:+.4f}' for v in d)} | 평균 {d.mean():+.4f}\n")
    return res, models


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    v = shap.TreeExplainer(model)(X).values
    return v[:, :, 1] if v.ndim == 3 else v


def compare_shap(models: dict, test: pd.DataFrame) -> pd.DataFrame:
    print("[2] 모델이 바뀌어도 SHAP 설명이 같은가 (테스트 2,000명)")
    print("  확률로 설명하는 모델과 로그 오즈로 설명하는 모델(부스팅)이 섞여 있어, 크기 대신 비중과 순위로 비교한다.")
    X = test[FEATURES]
    base = shap_values(models["본 분석의 Random Forest"], X)
    p0 = models["본 분석의 Random Forest"].predict_proba(X)[:, 1]
    rejected = p0 >= 0.5
    rows = {}
    for name, m in models.items():
        v = shap_values(m, X)
        share = np.abs(v).mean(0) / np.abs(v).mean(0).sum() * 100
        rows[name] = {**{KOR[f]: s for f, s in zip(FEATURES, share)},
                      "거절 고객의 첫째 이유가 같은 비율": (v[rejected].argmax(1) == base[rejected].argmax(1)).mean() * 100,
                      "첫째·둘째 이유 묶음이 같은 비율": np.mean([set(a) == set(b) for a, b in zip(
                          np.argsort(-v[rejected], 1)[:, :2], np.argsort(-base[rejected], 1)[:, :2])]) * 100}
    t = pd.DataFrame(rows).T
    with pd.option_context("display.width", 260):
        print("  " + t.round(1).to_string().replace("\n", "\n  "))
    print(f"  거절 고객: 본 분석 모델의 확률이 0.5 이상인 {rejected.sum()}명. 이유 = 연체 확률을 가장 크게 올린 변수.\n")
    return t


SCALERS = {"Standard": StandardScaler, "MinMax": MinMaxScaler, "Robust": RobustScaler}
ALGOS = {"K-Means": lambda k, s: KMeans(k, n_init=5, random_state=s),
         "Bisecting K-Means": lambda k, s: BisectingKMeans(k, n_init=5, random_state=s),
         "Gaussian Mixture": lambda k, s: GaussianMixture(k, n_init=2, random_state=s)}


def score_clustering(sc: str, algo: str, k: int, raw: np.ndarray, idx: np.ndarray, X_common: np.ndarray) -> dict:
    """후보 하나를 채점한다. 안정성: 고객 80%를 5번 따로 뽑아 배운 규칙들이
    같은 고객을 얼마나 같게 나누는지(ARI)를 10쌍의 평균으로 잰다."""
    X = SCALERS[sc]().fit_transform(raw)
    lab = ALGOS[algo](k, RANDOM_STATE).fit(X).predict(X)
    rng = np.random.default_rng(RANDOM_STATE)
    parts = [ALGOS[algo](k, s).fit(X[rng.choice(len(X), int(len(X) * 0.8), replace=False)]).predict(X) for s in range(5)]
    stable = np.mean([adjusted_rand_score(a, b) for a, b in combinations(parts, 2)])
    s = lab[idx]
    return {"스케일러": sc, "알고리즘": algo, "K": k, "Silhouette(자기 공간)": silhouette_score(X[idx], s),
            "Silhouette(같은 공간)": silhouette_score(X_common[idx], s),
            "Calinski-Harabasz": calinski_harabasz_score(X_common[idx], s),
            "Davies-Bouldin": davies_bouldin_score(X_common[idx], s),
            "안정성(ARI)": stable, "가장 작은 군집 %": np.bincount(lab, minlength=k).min() / len(lab) * 100}


def search_clusters(df: pd.DataFrame) -> pd.DataFrame:
    raw = df[FEATURES].to_numpy(float)
    X_common = StandardScaler().fit_transform(raw)
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(df), SAMPLE, replace=False))
    jobs = [(s, a, k) for s in SCALERS for a in ALGOS for k in K_RANGE]
    print(f"[3] 군집 자동 탐색: 스케일러 {len(SCALERS)} × 알고리즘 {len(ALGOS)} × K {K_RANGE[0]}~{K_RANGE[-1]} = {len(jobs)}개")
    print(f"  학습은 전체 고객, 지표는 표본 {SAMPLE:,}명. 정답이 없으므로 내부 지표로만 채점한다.")
    r = pd.DataFrame(Parallel(n_jobs=-1)(delayed(score_clustering)(s, a, k, raw, idx, X_common) for s, a, k in jobs))
    picks = {"Silhouette(자기 공간)": True, "Silhouette(같은 공간)": True, "Calinski-Harabasz": True,
             "Davies-Bouldin": False, "안정성(ARI)": True}
    print("  지표마다 1등이 다른가:")
    for m, high in picks.items():
        b = r.loc[r[m].idxmax() if high else r[m].idxmin()]
        print(f"    {m:<22} -> {b['스케일러']} + {b['알고리즘']}, K={b['K']} ({b[m]:.3f}, 가장 작은 군집 {b['가장 작은 군집 %']:.1f}%)")
    r["평균 순위"] = sum(r[m].rank(ascending=not high) for m, high in list(picks.items())[1:]) / 4
    r = r.sort_values("평균 순위").reset_index(drop=True)
    with pd.option_context("display.width", 260):
        print("  네 지표(자기 공간 제외)의 평균 순위 상위 5개:")
        print("  " + r.head(5).round(3).to_string().replace("\n", "\n  "))
        now = r[(r["스케일러"] == "Standard") & (r["알고리즘"] == "K-Means") & (r["K"] == 4)]
        print(f"  본 분석의 선택(Standard + K-Means, K=4)은 {len(r)}개 중 {now.index[0] + 1}위:")
        print("  " + now.round(3).to_string().replace("\n", "\n  "))
    best = r.groupby("스케일러")["Silhouette(자기 공간)"].max()
    print("  스케일러별 Silhouette 최고(자기 공간):", {k: round(v, 3) for k, v in best.items()})
    print("  -> 스케일러를 바꾸면 거리의 뜻이 바뀐다. 자기 공간의 Silhouette끼리 비교하면 '더 잘 나눈 것'이 아니라")
    print("     '점수가 잘 나오는 자'를 고르게 된다. 그래서 순위는 모두 같은 공간(StandardScaler)에서 다시 잰 값으로 매겼다.\n")
    top = r.iloc[0]
    X = SCALERS[top["스케일러"]]().fit_transform(raw)
    lab = ALGOS[top["알고리즘"]](top["K"], RANDOM_STATE).fit(X).predict(X)
    print(f"  평균 순위 1등({top['스케일러']} + {top['알고리즘']}, K={top['K']})의 군집별 6개월 연체 횟수 분포:")
    print("  " + pd.crosstab(pd.Series(lab, name="군집"), df["overdue_count_6m"].to_numpy(), colnames=["연체 횟수"])
          .to_string().replace("\n", "\n  ") + "\n")
    return r


def shuffled_score(X: np.ndarray, idx: np.ndarray, algo: str, k: int, seed: int) -> float:
    """변수마다 고객 순서를 따로 섞는다. 변수 하나하나의 분포는 그대로이고 변수끼리의 관계만 사라진다."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    return silhouette_score(Z[idx], ALGOS[algo](k, RANDOM_STATE).fit(Z).predict(Z)[idx])


def null_check(df: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    print(f"[4] 변수끼리의 관계를 섞어 없앤 데이터와 비교 ({N_SHUFFLE}번, Silhouette, StandardScaler 공간)")
    X = StandardScaler().fit_transform(df[FEATURES])
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X), SAMPLE, replace=False))
    top = r[r["스케일러"] == "Standard"].iloc[0]
    rows = []
    for tag, algo, k in dict.fromkeys([("본 분석", "K-Means", 4), ("자동 1등(Standard)", top["알고리즘"], int(top["K"])),
                                         ("Silhouette 1등", "K-Means", 2)]):
        real = silhouette_score(X[idx], ALGOS[algo](k, RANDOM_STATE).fit(X).predict(X)[idx])
        null = np.array(Parallel(n_jobs=-1)(delayed(shuffled_score)(X, idx, algo, k, s) for s in range(N_SHUFFLE)))
        rows.append({"대상": f"{tag}: {algo}, K={k}", "실제": real, "섞은 데이터 평균": null.mean(), "최저": null.min(), "최고": null.max()})
        print(f"  {rows[-1]['대상']}: 실제 {real:.4f} | 섞은 데이터 {null.mean():.4f} ({null.min():.4f} ~ {null.max():.4f})")
    return pd.DataFrame(rows)


def plot_all(shap_t: pd.DataFrame, r: pd.DataFrame) -> None:
    cols = [KOR[f] for f in FEATURES]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    left = np.zeros(len(shap_t))
    for c, color in zip(cols, ["#8d6a9f", "#d1495b", "#5c5c5c", "#edae49", "#66a182", "#2e86ab"]):
        ax.barh(shap_t.index, shap_t[c], left=left, color=color, label=c)
        for i, v in enumerate(shap_t[c]):
            if v > 6:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9)
        left += shap_t[c].to_numpy(float)
    ax.invert_yaxis()
    ax.set_xlabel("평균 |SHAP| 비중 (%)")
    ax.set_title("모델을 자동으로 바꿔도 설명의 순서가 같은가")
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    save_fig(fig, "automl_shap_agreement.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, col in zip(axes, ["Silhouette(자기 공간)", "Silhouette(같은 공간)"]):
        for (s, a), g in r.sort_values("K").groupby(["스케일러", "알고리즘"]):
            ax.plot(g["K"], g[col], marker={"K-Means": "o", "Bisecting K-Means": "s", "Gaussian Mixture": "^"}[a],
                    color={"Standard": "#2e86ab", "MinMax": "#d1495b", "Robust": "#edae49"}[s], alpha=0.8, label=f"{s} + {a}")
        ax.set_xlabel("K (군집 수)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Silhouette")
    axes[0].set_title("각자의 스케일러 공간에서 잰 값 (서로 비교할 수 없다)")
    axes[1].set_title("모두 StandardScaler 공간에서 다시 잰 값")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save_fig(fig, "automl_cluster_scores.png")


def main() -> None:
    df = load_data()
    now = load_artifact("model.joblib")["model"]
    tee = Tee("analysis_automl")
    start = time.time()
    setup_korean_font()
    train, test = train_test_split(df, test_size=0.2, stratify=df["is_overdue"], random_state=RANDOM_STATE)
    _, models = search_models(train, test, now)
    shap_t = compare_shap(models, test)
    r = search_clusters(df)
    null_check(df, r)
    plot_all(shap_t, r)
    print(f"\n완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
