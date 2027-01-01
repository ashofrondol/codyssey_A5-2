"""1단계: 고객 군집화 (스케일링 → K 선정 → K-Means → PCA 시각화 → 페르소나).

실행: uv run python src/steps/analysis_clustering.py
결과: logs/analysis_clustering.log, figures/cluster_*.png, figures/pca_*.png,
      artifacts/clustering.joblib (analysis_shap.py와 app.py가 읽는다)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import (ARTIFACT_DIR, FEATURES, KOR, RANDOM_STATE, TARGETS, Tee,
                    load_data, save_fig, setup_korean_font)

K_RANGE = range(2, 11)
CHOSEN_K = 4  # 선정 이유는 아래 choose_k()의 출력과 README "결정 2"와 docs/03_insight_report.md "최적 K 선정" 참고
STABILITY_SEEDS = range(5)

PALETTE = ["#d1495b", "#2e86ab", "#66a182", "#edae49", "#8d6a9f", "#5c5c5c"]


def check_preprocessing(df: pd.DataFrame) -> None:
    print("[1] 데이터 확인과 전처리")
    print(f"  행 {len(df):,}개, 컬럼 {df.shape[1]}개")
    print(f"  군집화 입력 변수 {len(FEATURES)}개: {FEATURES}")
    print(f"  제외한 타겟 변수: {TARGETS}")
    print(f"  결측치: {int(df[FEATURES].isna().sum().sum())}개")
    # 이상치 확인: IQR 규칙(Q1 - 1.5·IQR, Q3 + 1.5·IQR 밖)에 걸리는 값의 개수만 센다.
    q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
    iqr = q3 - q1
    out = ((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).sum()
    print("  IQR 규칙 밖의 값 개수 (제거하지 않음):")
    for f in FEATURES:
        print(f"    {f:<18} {int(out[f]):>4}개")
    print("  -> 연소득의 큰 값과 연체 횟수 3~4회는 생성 규칙에서 나온 '진짜' 값이다.")
    print("     특히 연체 횟수가 많은 고객은 리스크 분석의 핵심이라 지우지 않는다.\n")


def k_search(X: np.ndarray) -> pd.DataFrame:
    print("[2] K 후보별 Elbow(Inertia)와 Silhouette Score (전체 10,000건)")
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X, km.labels_)
        # 안정성: 시작점(seed)을 바꿔 다시 묶었을 때 Silhouette이 얼마나 흔들리나
        sils = [silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X))
                for s in STABILITY_SEEDS]
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": sil,
                     "sil_min": min(sils), "sil_max": max(sils)})
    res = pd.DataFrame(rows)
    res["inertia_drop_%"] = -res["inertia"].pct_change() * 100
    print(f"  {'K':>2} {'Inertia':>9} {'감소율':>7} {'Silhouette':>10} {'seed 5개 범위':>17}")
    for r in res.itertuples():
        drop = "" if np.isnan(r._6) else f"{r._6:6.1f}%"
        print(f"  {r.K:>2} {r.inertia:>9.0f} {drop:>7} {r.silhouette:>10.4f}   {r.sil_min:.4f} ~ {r.sil_max:.4f}")
    print()
    return res


def plot_k_selection(res: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(res["K"], res["inertia"], "o-", color="#2e86ab")
    ax.axvline(CHOSEN_K, color="#d1495b", ls="--", lw=1)
    ax.set_title("Elbow Method: K별 Inertia (군집 안 거리 제곱합)")
    ax.set_xlabel("K (군집 수)")
    ax.set_ylabel("Inertia")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(res["K"], res["silhouette"], "o-", color="#66a182", label="random_state=42")
    ax.fill_between(res["K"], res["sil_min"], res["sil_max"], color="#66a182", alpha=0.2,
                    label="seed 0~4 범위")
    ax.axvline(CHOSEN_K, color="#d1495b", ls="--", lw=1, label=f"선택 K={CHOSEN_K}")
    ax.set_title("Silhouette Score (1에 가까울수록 잘 나뉨)")
    ax.set_xlabel("K (군집 수)")
    ax.set_ylabel("Silhouette Score")
    ax.set_ylim(0, 0.2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    for a in axes:
        a.set_xticks(list(K_RANGE))
    save_fig(fig, "cluster_k_selection.png")


def choose_k(res: pd.DataFrame) -> None:
    print("[3] K 선정 (Silhouette 우선 → Elbow 보조 → 해석 가능성)")
    best = res.loc[res["silhouette"].idxmax()]
    chosen = res.loc[res["K"] == CHOSEN_K].iloc[0]
    print(f"  Silhouette 최대: K={int(best.K)} ({best.silhouette:.4f})")
    print(f"  선택한 K={CHOSEN_K}: Silhouette {chosen.silhouette:.4f} "
          f"(최대와 차이 {best.silhouette - chosen.silhouette:.4f})")
    print(f"  모든 K의 Silhouette: {res['silhouette'].min():.4f} ~ {res['silhouette'].max():.4f}"
          " -> 모두 0.25 미만이라 '뚜렷한 덩어리 없음' 수준이고, K끼리 차이도 작다.")
    print("  Elbow: Inertia 감소율이 K마다 서서히 줄어 뚜렷한 꺾임이 없다.")
    print("  -> 두 지표가 K를 강하게 정해 주지 못하므로, 명세 가이드의 마지막 기준인")
    print("     '페르소나의 해석 가능성'으로 정했다 (K별 군집 비교는 아래 [5] 참고).\n")


def fit_final(X: np.ndarray) -> KMeans:
    return KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=RANDOM_STATE).fit(X)


def name_personas(profile: pd.DataFrame) -> dict[int, str]:
    """군집 평균을 보고 이름을 붙인다. 군집 번호가 바뀌어도 같은 규칙으로 이름이 붙는다.

    이름의 각 단어는 실제 평균으로 확인해서 붙인다 (순서로 짐작하지 않는다).
    - 연체 횟수 평균이 가장 큰 군집 -> "연체 반복 고위험군"
    - 나머지는 부채 비율 평균이 전체 평균보다 크면 "고부채", 작으면 "저부채"
    - 고부채 군집은 나이 평균으로 세대를 붙인다 (40세 미만 "2030 청년층", 50세 이상 "5060 장년층", 그 사이 "4050 중년층")
    - 저부채 군집은 "안정층"
    """
    n = profile["n"] if "n" in profile else pd.Series(1, index=profile.index)
    debt_mean = float((profile["debt_ratio"] * n).sum() / n.sum())  # 고객 수로 가중한 전체 평균
    names: dict[int, str] = {}
    risk = profile["overdue_count_6m"].idxmax()
    names[risk] = "연체 반복 고위험군"
    for c in profile.index.drop(risk):
        age, debt = profile.loc[c, "age"], profile.loc[c, "debt_ratio"]
        if debt <= debt_mean:
            names[c] = "저부채 안정층"
        elif age < 40:
            names[c] = "고부채 2030 청년층"
        elif age >= 50:
            names[c] = "고부채 5060 장년층"
        else:
            names[c] = "고부채 4050 중년층"
    if len(set(names.values())) < len(names):  # 같은 이름이 두 번 나오면 구분이 안 되므로 평균값을 덧붙인다
        names = {c: f"{v} (나이 {profile.loc[c, 'age']:.0f}, 부채 {profile.loc[c, 'debt_ratio']:.2f})"
                 for c, v in names.items()}
    return {int(c): names[c] for c in sorted(names)}


def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, dict[int, str]]:
    print(f"[4] K={CHOSEN_K} 군집별 통계 (입력 변수 평균 + 군집 확정 뒤에 붙여 본 타겟 평균)")
    d = df.assign(cluster=labels)
    profile = d.groupby("cluster")[FEATURES + TARGETS].mean()
    profile["n"] = d.groupby("cluster").size()
    profile["share_%"] = profile["n"] / len(d) * 100
    names = name_personas(profile)
    profile["persona"] = [names[c] for c in profile.index]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        show = profile.copy()
        show[FEATURES + TARGETS] = show[FEATURES + TARGETS].round(2)
        show["share_%"] = show["share_%"].round(1)
        print(show.to_string())
    print("\n  군집별 6개월 연체 횟수 분포 (행 = 군집, 열 = 연체 횟수, 값 = 명)")
    print(pd.crosstab(d["cluster"], d["overdue_count_6m"]).to_string())
    print("\n  전체 평균:", {f: round(float(df[f].mean()), 2) for f in FEATURES + TARGETS})
    print("  (타겟 credit_score, is_overdue는 군집을 만들 때 쓰지 않았다. 만든 뒤에 '이 무리는 실제로 얼마나 위험했나'를 보는 데만 쓴다.)\n")
    return profile, names


def compare_k_interpretability(df: pd.DataFrame, X: np.ndarray) -> None:
    print("[5] K=2~5의 군집 모양 비교 (해석 가능성 판단 근거)")
    for k in [2, 3, 4, 5]:
        lab = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
        g = df.assign(c=lab).groupby("c")
        t = pd.DataFrame({
            "명": g.size(),
            "나이": g["age"].mean().round(1),
            "소득": g["annual_income"].mean().round(0),
            "소비": g["spending_score"].mean().round(1),
            "부채": g["debt_ratio"].mean().round(2),
            "카드": g["credit_card_count"].mean().round(1),
            "연체횟수": g["overdue_count_6m"].mean().round(2),
            "실제연체율%": (g["is_overdue"].mean() * 100).round(1),
        }).sort_values("실제연체율%", ascending=False)
        print(f"  K={k}")
        print("    " + t.to_string().replace("\n", "\n    "))
    print()


def plot_pca(X: np.ndarray, labels: np.ndarray, names: dict[int, str], km: KMeans) -> PCA:
    pca = PCA(n_components=len(FEATURES), random_state=RANDOM_STATE).fit(X)
    evr = pca.explained_variance_ratio_
    print("[6] PCA 설명된 분산 비율 (Explained Variance Ratio)")
    for i, v in enumerate(evr, 1):
        print(f"  PC{i}: {v * 100:5.1f}%  (누적 {evr[:i].sum() * 100:5.1f}%)")
    print("  -> 6개 축이 모두 16~18%로 비슷하다. 입력 변수끼리 상관이 거의 0이라 '정보가 몰린 방향'이 없기 때문이다.")
    corr = pd.DataFrame(X, columns=FEATURES).corr().abs().values
    print(f"  입력 변수끼리 상관계수 절댓값의 최대: {corr[~np.eye(len(FEATURES), dtype=bool)].max():.3f}")

    Z = pca.transform(X)[:, :2]
    C = pca.transform(km.cluster_centers_)[:, :2]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for c in sorted(names):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.45, color=PALETTE[c],
                   label=f"군집 {c}: {names[c]} ({m.sum():,}명)")
    ax.scatter(C[:, 0], C[:, 1], marker="X", s=220, c=[PALETTE[c] for c in range(len(C))],
               edgecolor="black", linewidth=1.2)
    mid = C.mean(axis=0)
    for c, (cx, cy) in enumerate(C):
        # 중심끼리 가까워 이름표가 겹치지 않도록, 중심들의 가운데에서 바깥쪽으로 이름표를 민다
        d = np.array([cx, cy]) - mid
        d = d / (np.linalg.norm(d) + 1e-9) * 34
        ax.annotate(f"중심 {c}", (cx, cy), xytext=(d[0], d[1]), textcoords="offset points", fontsize=9,
                    ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    ax.set_xlabel(f"PC1 (설명된 분산 {evr[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 (설명된 분산 {evr[1] * 100:.1f}%)")
    ax.set_title(f"K-Means(K={CHOSEN_K}) 군집의 PCA 2차원 산점도\n"
                 f"PC1 + PC2 = {evr[:2].sum() * 100:.1f}% (나머지 {100 - evr[:2].sum() * 100:.1f}%는 이 평면에 안 보임)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, markerscale=2)
    ax.grid(alpha=0.3)
    save_fig(fig, "cluster_pca_scatter.png")

    # PC는 원래 변수가 아니라 '원래 변수 6개를 섞은 새 축'이다. 섞은 비율(loading)을 그린다.
    load = pd.DataFrame(pca.components_[:2].T, index=[KOR[f] for f in FEATURES], columns=["PC1", "PC2"])
    print("\n  PC1, PC2를 만드는 원래 변수의 비율 (loading, 표준화된 변수 기준)")
    print("  " + load.round(3).to_string().replace("\n", "\n  "))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    load.plot.barh(ax=ax, color=["#2e86ab", "#edae49"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("PC1, PC2는 원래 변수 6개를 이만큼씩 섞은 새 축이다 (loading)")
    ax.set_xlabel("loading (섞는 비율, 제곱합 = 1)")
    ax.grid(alpha=0.3, axis="x")
    save_fig(fig, "pca_loadings.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar([f"PC{i}" for i in range(1, len(evr) + 1)], evr * 100, color="#2e86ab", label="각 축")
    ax.plot([f"PC{i}" for i in range(1, len(evr) + 1)], np.cumsum(evr) * 100, "o-", color="#d1495b", label="누적")
    for i, v in enumerate(evr * 100):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("설명된 분산 비율 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("PCA Explained Variance Ratio")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "pca_explained_variance.png")
    print()
    return pca


def plot_profile(profile: pd.DataFrame, df: pd.DataFrame, names: dict[int, str]) -> None:
    cols = FEATURES + TARGETS
    z = (profile[cols] - df[cols].mean()) / df[cols].std()  # 전체 평균에서 표준편차 몇 개만큼 벗어났나
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(cols)), [KOR[c] + ("\n(군집에 안 씀)" if c in TARGETS else "") for c in cols],
                  rotation=25, ha="right")
    ax.set_yticks(range(len(z)), [f"{c}: {names[c]}" for c in z.index])
    for i in range(len(z)):
        for j, col in enumerate(cols):
            raw = profile[col].iloc[i]
            txt = f"{raw * 100:.1f}%" if col == "is_overdue" else (f"{raw:.2f}" if raw < 10 else f"{raw:,.0f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if abs(z.values[i, j]) > 0.9 else "black")
    ax.axvline(len(FEATURES) - 0.5, color="black", lw=2)
    fig.colorbar(im, ax=ax, label="전체 평균 대비 (표준편차 단위)")
    ax.set_title("군집별 평균 (색 = 전체 평균보다 높으면 빨강, 낮으면 파랑)")
    save_fig(fig, "cluster_profile_heatmap.png")


def main() -> None:
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    tee = Tee("analysis_clustering")
    start = time.time()
    setup_korean_font()
    check_preprocessing(df)

    scaler = StandardScaler().fit(df[FEATURES])
    X = scaler.transform(df[FEATURES])
    print("  StandardScaler 적용: 각 변수를 (값 - 평균) / 표준편차로 바꿨다.")
    print("  스케일링 전 표준편차:", {f: round(float(df[f].std()), 2) for f in FEATURES})
    print("  스케일링 후 표준편차:", {f: round(float(X[:, i].std()), 2) for i, f in enumerate(FEATURES)})
    print()

    res = k_search(X)
    plot_k_selection(res)
    choose_k(res)
    km = fit_final(X)
    labels = km.labels_
    profile, names = profile_clusters(df, labels)
    compare_k_interpretability(df, X)
    pca = plot_pca(X, labels, names, km)
    plot_profile(profile, df, names)

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "pca": pca, "names": names, "profile": profile,
                 "labels": labels, "k_search": res}, ARTIFACT_DIR / "clustering.joblib")
    print("  저장: artifacts/clustering.joblib (scaler, kmeans, pca, 페르소나 이름, 군집 번호)")
    print(f"\n완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
