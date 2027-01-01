"""보너스 2: K-Means와 Hierarchical(Agglomerative, Ward), DBSCAN 비교.

실행: uv run python src/experiments/analysis_cluster_compare.py   (analysis_clustering.py를 먼저 실행해야 한다)
결과: logs/analysis_cluster_compare.log, figures/compare_*.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import (FEATURES, RANDOM_STATE, Tee, load_artifact, load_data,
                    save_fig, setup_korean_font)

SAMPLE = 3000  # Hierarchical은 고객 쌍마다 거리를 저장해서 메모리가 n²로 늘어난다. 3,000명 표본으로 비교한다.
MIN_SAMPLES = 12  # DBSCAN: 2 × 변수 개수(6) 경험 규칙
COLORS = ["#d1495b", "#2e86ab", "#66a182", "#edae49", "#8d6a9f", "#5c5c5c"]


def profile(df: pd.DataFrame, lab: np.ndarray) -> pd.DataFrame:
    g = df.assign(c=lab).groupby("c")
    return pd.DataFrame({
        "명": g.size(), "나이": g["age"].mean().round(1), "소득": g["annual_income"].mean().round(0),
        "소비": g["spending_score"].mean().round(1), "부채": g["debt_ratio"].mean().round(2),
        "카드": g["credit_card_count"].mean().round(1), "연체횟수": g["overdue_count_6m"].mean().round(2),
        "실제연체율%": (g["is_overdue"].mean() * 100).round(1)})


def main() -> None:
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    clus = load_artifact("clustering.joblib")
    tee = Tee("analysis_cluster_compare")
    start = time.time()
    setup_korean_font()
    k = clus["kmeans"].n_clusters
    X_all = clus["scaler"].transform(df[FEATURES])
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.sort(rng.choice(len(df), SAMPLE, replace=False))
    X, d = X_all[idx], df.iloc[idx].reset_index(drop=True)
    km_lab = clus["labels"][idx]
    print(f"표본 {SAMPLE:,}명 (seed {RANDOM_STATE}), 같은 StandardScaler 공간에서 비교. K-Means는 전체로 학습한 K={k} 결과를 그대로 쓴다.\n")

    # 1) Hierarchical (Ward): 가장 가까운 두 무리를 하나씩 합쳐 나간다. 같은 K로 잘라 비교한다.
    print(f"[1] Agglomerative Clustering (Ward 연결, K={k})")
    hc_lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    print("  " + profile(d, hc_lab).sort_values("실제연체율%", ascending=False).to_string().replace("\n", "\n  "))

    Z = linkage(X, method="ward")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-(k - 1), 2], no_labels=True)
    ax.axhline(Z[-(k - 1), 2], color="#d1495b", ls="--", lw=1, label=f"K={k}로 자르는 높이")
    ax.set_title("Hierarchical(Ward) 덴드로그램: 위로 갈수록 큰 무리로 합쳐진다 (마지막 30개 가지만 표시)")
    ax.set_ylabel("합칠 때 늘어나는 거리(Ward)")
    ax.legend()
    save_fig(fig, "compare_dendrogram.png")
    heights = Z[-8:, 2][::-1]
    print("  마지막 8번 합칠 때의 높이(큰 것부터):", np.round(heights, 1).tolist())
    print("  -> 높이가 계단처럼 크게 뛰는 곳이 없으면 '자연스러운 K'가 없다는 뜻이다.\n")

    # 2) DBSCAN: 반지름 eps 안에 (자기 자신 포함) min_samples개 이상인 '빽빽한 곳'을 이어 붙인다.
    #    kneighbors(X)는 자기 자신을 첫 이웃(거리 0)으로 돌려주므로, 아래 k-거리는 '자기 포함 min_samples번째로
    #    가까운 점까지 거리'다. 이 거리가 eps 이하인 점이 정확히 핵심 점이다.
    print(f"[2] DBSCAN (min_samples={MIN_SAMPLES})")
    nn = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X)
    kd = np.sort(nn.kneighbors(X)[0][:, -1])
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(kd, color="#2e86ab")
    ax.set_title(f"k-거리 그래프 (자기 포함 {MIN_SAMPLES}번째로 가까운 점까지 거리, 오름차순)")
    ax.set_xlabel("고객 (거리 순)")
    ax.set_ylabel("거리")
    ax.grid(alpha=0.3)
    print(f"  자기 포함 {MIN_SAMPLES}번째로 가까운 점까지 거리 분위수: 50% {np.percentile(kd, 50):.2f}, 90% {np.percentile(kd, 90):.2f}, "
          f"95% {np.percentile(kd, 95):.2f}, 99% {np.percentile(kd, 99):.2f}")
    rows = []
    for eps in [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
        lab = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X)
        n_c = len(set(lab)) - (1 if -1 in lab else 0)
        sizes = sorted(pd.Series(lab[lab >= 0]).value_counts().tolist(), reverse=True)
        rows.append((eps, n_c, (lab == -1).mean() * 100, sizes[:4]))
        print(f"  eps {eps:.1f}: 군집 {n_c}개, 노이즈 {(lab == -1).mean() * 100:5.1f}%, 큰 군집 크기 {sizes[:4]}")
        ax.axhline(eps, color="gray", lw=0.5, ls=":")
    save_fig(fig, "compare_dbscan_kdistance.png")
    eps_pick = float(np.percentile(kd, 90).round(1))
    db_lab = DBSCAN(eps=eps_pick, min_samples=MIN_SAMPLES).fit_predict(X)
    print(f"  k-거리 90% 지점 eps={eps_pick}을 대표 결과로 쓴다: 군집 {len(set(db_lab)) - (-1 in db_lab)}개, "
          f"노이즈 {(db_lab == -1).mean() * 100:.1f}%")
    lab12 = DBSCAN(eps=1.2, min_samples=MIN_SAMPLES).fit_predict(X)
    print("  참고: eps=1.2일 때 군집별 특징 (-1 = 노이즈)")
    print("  " + profile(d, lab12).to_string().replace("\n", "\n  "))
    print("  -> 연체 횟수는 0, 1, 2…처럼 띄엄띄엄한 값이라, 같은 연체 횟수끼리 '층'을 이뤄 밀도가 이어진다.")
    print("     DBSCAN은 그 층(연체 0회, 1회)을 따라 나누고, 연체 2회 이상인 드문 고객은 노이즈로 떨어뜨린다.")
    print("  노이즈(-1)로 빠진 고객의 특징:")
    print("  " + profile(d, np.where(db_lab == -1, "노이즈", "군집")).to_string().replace("\n", "\n  "))
    print()

    # 3) 비교 지표
    print("[3] 비교 (같은 표본 3,000명)")
    def sil(lab):
        m = lab >= 0
        return silhouette_score(X[m], lab[m]) if len(set(lab[m])) > 1 else float("nan")
    tbl = pd.DataFrame({
        "방법": ["K-Means", "Hierarchical(Ward)", f"DBSCAN(eps={eps_pick})"],
        "군집 수": [k, k, len(set(db_lab)) - (-1 in db_lab)],
        "노이즈%": [0.0, 0.0, round((db_lab == -1).mean() * 100, 1)],
        "Silhouette": [round(sil(km_lab), 4), round(sil(hc_lab), 4), round(sil(db_lab), 4)],
        "K-Means와 ARI": [1.0, round(adjusted_rand_score(km_lab, hc_lab), 4), round(adjusted_rand_score(km_lab, db_lab), 4)],
    })
    print("  " + tbl.to_string(index=False).replace("\n", "\n  "))
    hi_km = profile(d, km_lab)["연체횟수"].idxmax()
    hi_hc = profile(d, hc_lab)["연체횟수"].idxmax()
    a, b = km_lab == hi_km, hc_lab == hi_hc
    print(f"  두 방법의 '연체 횟수가 가장 많은 군집' 겹침: K-Means {a.sum()}명, Ward {b.sum()}명, 공통 {(a & b).sum()}명 "
          f"(Jaccard {(a & b).sum() / (a | b).sum():.3f})")
    print("  ARI(Adjusted Rand Index): 두 나눔이 같으면 1, 무작위 수준이면 0.")
    print("  DBSCAN의 Silhouette은 군집이 1개라 계산할 수 없다(NaN). 노이즈는 Silhouette 계산에서 뺀다.\n")

    pca = clus["pca"]
    P = pca.transform(X)[:, :2]
    # 색 맞추기: Ward 군집마다 가장 많이 겹치는 K-Means 군집을 1:1로 짝지어(헝가리안 방법) 같은 색을 준다.
    cont = pd.crosstab(hc_lab, km_lab).reindex(index=range(k), columns=range(k), fill_value=0).to_numpy()
    rows, cols = linear_sum_assignment(-cont)
    hc_to_km = dict(zip(rows, cols))
    print("  그림 색 맞춤 (Ward 군집 -> 가장 많이 겹치는 K-Means 군집): "
          + ", ".join(f"{h}->{c} ({cont[h, c]}명)" for h, c in hc_to_km.items()))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharex=True, sharey=True)
    for ax, lab, title, method in zip(axes, [km_lab, hc_lab, db_lab],
                                      [f"K-Means (K={k})", f"Hierarchical Ward (K={k}, 색은 겹치는 K-Means 군집에 맞춤)",
                                       f"DBSCAN (eps={eps_pick})"], ["km", "hc", "db"]):
        for c in sorted(set(lab)):
            m = lab == c
            if c == -1:  # 노이즈는 위에 검은 x로 그려 눈에 띄게 한다
                ax.scatter(P[m, 0], P[m, 1], s=14, marker="x", color="black", lw=0.8, zorder=3,
                           label=f"노이즈 ({m.sum()})")
                continue
            if method == "km":
                color, label = COLORS[c], f"군집 {c} ({m.sum()})"
            elif method == "hc":
                color, label = COLORS[hc_to_km[c]], f"군집 {c} ≈ K-Means {hc_to_km[c]} ({m.sum()})"
            else:
                color, label = "#8d6a9f", f"군집 {c} ({m.sum()})"
            ax.scatter(P[m, 0], P[m, 1], s=5, alpha=0.5, color=color, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PC1")
        ax.legend(fontsize=7, markerscale=2, loc="upper right")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PC2")
    fig.suptitle("같은 고객 3,000명을 세 방법으로 나눈 결과 (PCA 평면)")
    save_fig(fig, "compare_methods_pca.png")
    print(f"완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
