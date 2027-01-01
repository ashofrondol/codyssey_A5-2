"""모델 구조와 동작 원리 그림: 실제 데이터와 학습한 모델로 '안에서 무슨 일이 일어나는지' 그린다.

실행: uv run python src/experiments/architecture.py   (analysis_clustering.py, analysis_shap.py를 먼저 실행해야 한다)
결과: logs/architecture.log, figures/arch_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import (FEATURES, KOR, RANDOM_STATE, Tee, load_artifact, load_data,
                    save_fig, setup_korean_font)
from simple_kmeans import simple_kmeans

PALETTE = ["#d1495b", "#2e86ab", "#66a182", "#edae49"]
REJECT_ID = APPROVE_ID = -1  # main()에서 artifacts/model.joblib에 저장된 거절·승인 대표 고객 번호로 채운다
KMEANS_DEMO_SEED = 3  # 직접 구현 K-Means의 시작점 (중심이 눈에 띄게 움직이는 예를 보여 주려고 고정)


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=color, ec="#333333", lw=1, alpha=0.9))
    ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontsize=10, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=8, linespacing=1.4)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#333333", lw=1.2))


def pipeline(df, clus, m, base, test_n):
    print("[1] 전체 구조 (파이프라인)")
    km, pca, rf = clus["kmeans"], clus["pca"], m["model"]
    evr = pca.explained_variance_ratio_[:2] * 100
    depths = [t.get_depth() for t in rf.estimators_]
    leaves = [t.get_n_leaves() for t in rf.estimators_]
    print(f"  데이터 {len(df):,}명 × 입력 {len(FEATURES)}개 | K-Means 중심 {km.n_clusters}개, 반복 {km.n_iter_}회")
    print(f"  PCA 두 축 {evr[0]:.1f}% + {evr[1]:.1f}% | Random Forest 나무 {len(rf.estimators_)}그루, "
          f"깊이 평균 {np.mean(depths):.1f} (최대 {max(depths)}), 잎 평균 {np.mean(leaves):.0f}개")
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    W, H = 2.3, 1.45
    xs = [0.1, 3.0, 5.9, 8.8, 11.6]
    # 위 줄: 군집화
    ax.text(0.1, 5.6, "① 군집화: 우리 고객은 누구인가 (정답 없이)", fontsize=11, fontweight="bold", va="top")
    top = 3.3
    box(ax, xs[0], top, W, H, "finance_data.csv", f"{len(df):,}명\n입력 6개 + 정답 2개\n(정답은 군집에 안 씀)", "#f2f2f2")
    box(ax, xs[1], top, W, H, "StandardScaler", "변수마다\n(값 - 평균) / 표준편차\n→ 평균 0, 표준편차 1", "#e3eef6")
    box(ax, xs[2], top, W, H, f"K-Means (K={km.n_clusters})",
        f"중심 {km.n_clusters}개를 두고\n배정 ↔ 이동 반복\n({km.n_iter_}번 만에 멈춤)", "#e3eef6")
    box(ax, xs[3], top, W, H, "페르소나 4개", "군집별 평균을 보고\n이름을 붙임\n(실제 연체율 2.9~38.9%)", "#fbe9d0")
    ax.add_patch(FancyBboxPatch((xs[2] - 0.4, 5.0), W + 0.8, 0.42, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc="#ffffff", ec="#333333", lw=0.8))
    ax.text(xs[2] + W / 2, 5.21, f"PCA 6차원 → 2차원 ({evr.sum():.1f}%), 그림용", ha="center", va="center", fontsize=8)
    for x in xs[:3]:
        arrow(ax, x + W, top + H / 2, x + 2.9, top + H / 2)
    arrow(ax, xs[2] + W / 2, top + H, xs[2] + W / 2, 4.98)
    # 아래 줄: 분류 + 설명
    ax.text(0.1, 2.75, "② 분류와 설명: 대출을 줄까, 왜 그렇게 판정했나 (정답 is_overdue로 학습)", fontsize=11,
            fontweight="bold", va="top")
    bot = 0.4
    box(ax, xs[0], bot, W, H, "학습 / 테스트 분할", f"학습 {len(df) - test_n:,}명\n테스트 {test_n:,}명\n(연체 비율 같게)", "#f2f2f2")
    box(ax, xs[1], bot, W, H, "Random Forest",
        f"나무 {len(rf.estimators_)}그루\n깊이 ≤ {rf.max_depth}, 잎 ≥ {rf.min_samples_leaf}명\n연체에 무게 약 7.3배", "#e5f2ea")
    box(ax, xs[2], bot, W, H, "연체 확률", "나무 200그루의\n확률을 평균\n0.5 이상이면 거절", "#e5f2ea")
    box(ax, xs[3], bot, W, H, "SHAP TreeExplainer", f"예측 = 기준값 {base:.2f}\n+ 변수별 기여 6개\n(나무 길을 따라 정확히)", "#fbe9d0")
    box(ax, xs[4], bot, W, H, "고객 설명", "거절 사유 상위 3개\n문장으로 안내\n(대시보드 app.py)", "#fdf3c4")
    for x in xs[:4]:
        arrow(ax, x + W, bot + H / 2, x + 2.9, bot + H / 2)
    arrow(ax, xs[3] + W / 2, top, xs[3] + W / 2, bot + H)
    ax.text(xs[3] + W / 2 + 0.1, (top + bot + H) / 2, "군집별 평균 SHAP으로\n페르소나의 '이유' 설명", fontsize=8, va="center")
    ax.set_title("전체 구조: 숫자가 어떤 순서로 흘러가나", fontsize=13)
    save_fig(fig, "arch_pipeline.png")


def kmeans_steps(X, pca):
    print("\n[2] K-Means가 중심을 옮기는 과정 (직접 구현한 Lloyd 알고리즘, 시작점 무작위)")
    res = simple_kmeans(X, 4, seed=KMEANS_DEMO_SEED, keep_history=True)
    hist = res["history"]
    prev = None
    for i, (_, lab, inertia) in enumerate(hist, start=1):
        moved = len(lab) if prev is None else int((lab != prev).sum())
        prev = lab
        if i <= 6 or i % 10 == 0 or i >= len(hist) - 1:
            print(f"  {i:>2}번째 배정: inertia {inertia:,.0f}, 무리를 바꾼 고객 {moved:,}명, "
                  f"무리 크기 {np.bincount(lab, minlength=4).tolist()}")
    print(f"  -> {len(hist)}번째 배정에서 바뀐 고객이 0명이라 멈췄다. 최종 inertia {res['inertia']:,.0f}")
    print("     처음 몇 번에 inertia가 크게 줄고, 그 뒤 수십 번은 경계에 있는 고객이 몇 명씩 옆 무리로 옮겨 가며 중심이 천천히 미끄러진다.")
    print("     자연스러운 무리가 없는 데이터(Silhouette 0.13)라 경계가 넓어서다.")
    P = pca.transform(X)[:, :2]
    show = [0, 1, 4, len(hist) - 1]
    path = np.array([pca.transform(h[0])[:, :2] for h in hist])  # (단계, 중심, 2)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharex=True, sharey=True)
    for ax, s in zip(axes, show):
        centers, lab, inertia = hist[s]
        for c in range(4):
            mk = lab == c
            ax.scatter(P[mk, 0], P[mk, 1], s=3, alpha=0.25, color=PALETTE[c])
        for c in range(4):
            ax.plot(path[: s + 1, c, 0], path[: s + 1, c, 1], "-", color="black", lw=1)
        C = path[s]
        ax.scatter(C[:, 0], C[:, 1], s=160, marker="X", color=PALETTE, edgecolor="black", linewidth=1.2, zorder=3)
        title = "시작: 고객 4명을 무작위 중심으로" if s == 0 else (f"{s + 1}번째 배정 (멈춤)" if s == len(hist) - 1 else f"{s + 1}번째 배정")
        ax.set_title(f"{title}\ninertia {inertia:,.0f}", fontsize=10)
        ax.set_xlabel("PC1")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PC2")
    fig.suptitle("K-Means의 반복: 가까운 중심에 배정 → 무리의 평균으로 중심 이동 (X = 중심, 검은 선 = 지나온 길)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "arch_kmeans_steps.png")
    return res


def pca_demo(df, clus):
    print("\n[3] PCA가 하는 일: 축을 돌려 정보가 많은 방향을 첫 축으로")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(df), 1500, replace=False)
    pair = ["annual_income", "credit_score"]  # 서로 관련이 큰 두 값으로 '회전'을 보여 준다 (그림 설명용)
    Z = StandardScaler().fit_transform(df[pair])
    p2 = PCA(2).fit(Z)
    r = np.corrcoef(Z.T)[0, 1]
    print(f"  예시: 연소득과 신용 점수 (상관 {r:.2f}) -> PC1 {p2.explained_variance_ratio_[0] * 100:.1f}%, "
          f"PC2 {p2.explained_variance_ratio_[1] * 100:.1f}%")
    print(f"  PC1 방향 = {p2.components_[0].round(3).tolist()} (두 변수를 거의 같은 비율로 섞은 대각선)")
    evr6 = clus["pca"].explained_variance_ratio_ * 100
    print(f"  실제 입력 6개(서로 상관 거의 0): {np.round(evr6, 1).tolist()} -> 축마다 1/6 = 16.7% 근처로 고르다")
    T = p2.transform(Z)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.scatter(Z[idx, 0], Z[idx, 1], s=4, alpha=0.3, color="#2e86ab")
    for i, (vec, var) in enumerate(zip(p2.components_, p2.explained_variance_)):
        v = vec * np.sqrt(var) * 2
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#d1495b", lw=2))
        ax.text(v[0] * 1.1, v[1] * 1.1, f"PC{i + 1}", color="#d1495b", fontsize=11, fontweight="bold")
    ax.set_xlabel("연소득 (표준화)")
    ax.set_ylabel("신용 점수 (표준화)")
    ax.set_title(f"① 원래 축: 두 값이 함께 움직인다 (상관 {r:.2f})")
    ax.set_xlim(-3.6, 4.2)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(T[idx, 0], T[idx, 1], s=4, alpha=0.3, color="#2e86ab")
    ax.set_xlabel(f"PC1 ({p2.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({p2.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.set_title("② 축을 돌린 뒤: 퍼짐이 거의 PC1 하나에 모인다")
    ax.set_xlim(-3.6, 4.2)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.bar([f"PC{i}" for i in range(1, 7)], evr6, color="#66a182")
    ax.axhline(100 / 6, color="gray", ls="--", lw=1, label="1/6 = 16.7%")
    for i, v in enumerate(evr6):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("설명된 분산 (%)")
    ax.set_title("③ 이 과제의 입력 6개: 돌려도 한쪽으로 안 모인다")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("PCA = 데이터가 가장 넓게 퍼진 방향으로 축을 돌리는 것 (①②는 설명용 예시, ③은 실제 군집화 입력)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "arch_pca.png")


def forest_demo(df, rf, test):
    print("\n[4] Random Forest: 나무 여러 그루가 각자 확률을 내고 평균한다")
    t0 = rf.estimators_[0]
    root_f = FEATURES[t0.tree_.feature[0]]
    print(f"  첫 번째 나무: 깊이 {t0.get_depth()}, 잎 {t0.get_n_leaves()}개, 맨 위 질문 '{KOR[root_f]} ≤ {t0.tree_.threshold[0]:.1f}?'")
    roots = [FEATURES[t.tree_.feature[0]] for t in rf.estimators_]
    counts = {KOR[f]: roots.count(f) for f in FEATURES if roots.count(f)}
    print(f"  200그루의 맨 위 질문 변수: {counts}")
    uniq = np.mean([t.tree_.n_node_samples[0] for t in rf.estimators_])  # 뿌리에 온 서로 다른 고객 수
    print(f"  나무마다 다른 점: 학습 고객을 복원 추출(class_weight로 연체 고객이 더 잘 뽑혀, 서로 다른 고객은 평균 {uniq:,.0f}명 = 약 {uniq / 8000:.0%}), 질문마다 변수를 √6 ≈ 2개만 후보로 봄")
    x = df.loc[[REJECT_ID], FEATURES]
    per_tree = np.array([t.predict_proba(x.values)[0, 1] for t in rf.estimators_])
    p = rf.predict_proba(x)[0, 1]
    print(f"  고객 #{REJECT_ID}: 나무 200그루의 연체 확률 평균 {per_tree.mean():.4f} = predict_proba {p:.4f}, "
          f"0.5 이상이라고 답한 나무 {(per_tree >= 0.5).sum()}그루, 최소 {per_tree.min():.3f}, 최대 {per_tree.max():.3f}")
    fig = plt.figure(figsize=(16, 6))
    ax = fig.add_axes([0.0, 0.0, 0.64, 0.92])
    plot_tree(t0, max_depth=2, feature_names=[KOR[f] for f in FEATURES], class_names=["정상", "연체"],
              filled=True, impurity=True, proportion=True, rounded=True, fontsize=8, ax=ax, precision=2)
    for t in ax.texts:  # 기본 여백이 좁아 글자가 칸 테두리에 닿으므로 여백을 넓힌다
        if t.get_bbox_patch() is not None:
            t.get_bbox_patch().set_boxstyle("round", pad=0.9)
    ax.set_title("나무 1그루의 위쪽 3층 (실제로는 깊이 최대 8까지 내려감)\n각 칸: 질문, 지니 불순도, 고객 비율, [정상, 연체] 무게 비율", fontsize=10)
    ax = fig.add_axes([0.69, 0.12, 0.3, 0.72])
    ax.hist(per_tree, bins=25, color="#66a182", edgecolor="white")
    ax.axvline(p, color="#d1495b", lw=2, label=f"평균 = 최종 확률 {p:.3f}")
    ax.axvline(0.5, color="gray", ls="--", lw=1, label="거절 기준 0.5")
    ax.set_xlabel("나무 한 그루가 낸 연체 확률")
    ax.set_ylabel("나무 수")
    ax.set_title(f"고객 #{REJECT_ID}에게 나무 200그루가 낸 답")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save_fig(fig, "arch_random_forest.png")


def shap_steps(df, rf, base):
    print("\n[5] SHAP: 기준값에서 시작해 변수 하나씩 기여를 더해 예측에 도착")
    ex = shap.TreeExplainer(rf)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, cid, title in zip(axes, [REJECT_ID, APPROVE_ID], ["거절", "승인"]):
        x = df.loc[[cid], FEATURES]
        sv = ex(x).values
        sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        p = rf.predict_proba(x)[0, 1]
        order = np.argsort(-np.abs(sv))
        cum = base
        print(f"  고객 #{cid} ({title}): 기준값 {base:.4f}", end="")
        ax.axhline(base, color="gray", lw=0.8, ls=":")
        ax.bar(0, base, color="#bbbbbb")
        ax.text(0, base + 0.01, f"{base:.3f}", ha="center", va="bottom", fontsize=8)
        labels = ["기준값\n(평균 예측)"]
        for i, j in enumerate(order, start=1):
            f, v = FEATURES[j], sv[j]
            ax.bar(i, v, bottom=cum, color="#d1495b" if v > 0 else "#2e86ab")
            ax.text(i, max(cum, cum + v) + 0.01, f"{v:+.3f}", ha="center", va="bottom", fontsize=8)
            ax.plot([i - 1 + 0.4, i - 0.4], [cum, cum], color="black", lw=0.6)
            cum += v
            val = x.iloc[0][f]
            labels.append(f"{KOR[f]}\n= {val:g}")
            print(f" {v:+.4f}({f})", end="")
        n = len(order) + 1
        ax.plot([n - 1 + 0.4, n - 0.4], [cum, cum], color="black", lw=0.6)
        ax.bar(n, p, color="#5c5c5c")
        ax.text(n, p + 0.01, f"{p:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        labels.append("예측\n연체 확률")
        print(f" = {cum:.4f} (predict_proba {p:.4f})")
        ax.axhline(0.5, color="#d1495b", ls="--", lw=0.8)
        ax.set_xticks(range(n + 1), labels, fontsize=7.5)
        ax.set_ylim(0, 0.95)
        ax.set_ylabel("연체 확률")
        ax.set_title(f"{title} 고객 #{cid}: 기준값 {base:.3f} + 기여 6개 = {p:.3f}")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("SHAP의 덧셈: 예측 확률 = 기준값 + 변수별 기여 (빨강은 연체 확률을 올림, 파랑은 내림, 큰 것부터)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "arch_shap_steps.png")


def density_and_tree(df, clus):
    print("\n[6] DBSCAN과 Hierarchical이 묶는 방식 (작은 실제 표본으로)")
    rng = np.random.default_rng(RANDOM_STATE)
    X_all = clus["scaler"].transform(df[FEATURES])
    # DBSCAN: 연소득과 부채 비율 두 변수(표준화)로 고객 120명만 그려 이웃 원을 보여 준다
    idx = rng.choice(len(df), 120, replace=False)
    Z = X_all[idx][:, [FEATURES.index("annual_income"), FEATURES.index("debt_ratio")]]
    eps, ms = 0.35, 4
    db = DBSCAN(eps=eps, min_samples=ms).fit(Z)
    core = np.zeros(len(Z), bool)
    core[db.core_sample_indices_] = True
    noise = db.labels_ == -1
    border = ~core & ~noise
    print(f"  DBSCAN 예시 (고객 120명, 2변수, eps={eps}, min_samples={ms}): 핵심 {core.sum()}명, 경계 {border.sum()}명, "
          f"노이즈 {noise.sum()}명, 군집 {len(set(db.labels_)) - (1 if noise.any() else 0)}개")
    # Hierarchical: 고객 12명을 6개 변수(표준화)로 Ward 연결
    idx12 = rng.choice(len(df), 12, replace=False)
    Zh = linkage(X_all[idx12], method="ward")
    grp = fcluster(Zh, 4, criterion="maxclust")
    print("  Hierarchical 예시 (고객 12명, Ward): 합친 순서와 높이")
    for i, (a, b, h, n) in enumerate(Zh, start=1):
        print(f"    {i:>2}번째: 무리 {int(a)} + 무리 {int(b)} -> 높이 {h:.2f}, {int(n)}명")
    print(f"  K=4로 자르면 무리: {grp.tolist()}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    for i in np.where(core)[0]:
        ax.add_patch(Circle(Z[i], eps, fc="#999999", alpha=0.05, ec="#999999", lw=0.3))
    cl_colors = ["#2e86ab", "#66a182", "#8d6a9f", "#edae49", "#d1495b", "#5c5c5c"]
    cols = np.array([cl_colors[c % len(cl_colors)] if c >= 0 else "lightgray" for c in db.labels_])
    ax.scatter(Z[core, 0], Z[core, 1], s=34, c=cols[core], edgecolor="black", lw=0.6, label=f"핵심 (원 안에 자기 포함 ≥ {ms}명) {core.sum()}명")
    ax.scatter(Z[border, 0], Z[border, 1], s=34, c=cols[border], edgecolor="black", lw=0.6, marker="^",
               label=f"경계 (핵심의 원 안, 스스로는 핵심 아님) {border.sum()}명")
    ax.scatter(Z[noise, 0], Z[noise, 1], s=28, color="lightgray", edgecolor="black", lw=0.5, marker="s", label=f"노이즈 {noise.sum()}명")
    ax.set_aspect("equal")
    ax.set_xlabel("연소득 (표준화)")
    ax.set_ylabel("부채 비율 (표준화)")
    n_cl = len(set(db.labels_)) - (1 if noise.any() else 0)
    ax.set_title(f"DBSCAN: 반지름 {eps} 원 안에 자기 포함 {ms}명 이상이면 '핵심'\n핵심끼리 이어진 덩어리 = 군집 (색, {n_cl}개), 아무 데도 못 낀 점 = 노이즈")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", mfc="white", mec="black", label=f"핵심 (원 안에 자기 포함 ≥ {ms}명) {core.sum()}명"),
               Line2D([], [], ls="", marker="^", mfc="white", mec="black", label=f"경계 (핵심의 원 안, 스스로는 핵심 아님) {border.sum()}명"),
               Line2D([], [], ls="", marker="s", mfc="lightgray", mec="black", label=f"노이즈 {noise.sum()}명")]
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
    ax.grid(alpha=0.3)
    ax = axes[1]
    cut = (Zh[-3, 2] + Zh[-4, 2]) / 2
    dendrogram(Zh, labels=[f"#{df.index[i]}" for i in idx12], ax=ax, color_threshold=cut, leaf_font_size=8,
               above_threshold_color="#5c5c5c")
    ax.axhline(cut, color="#d1495b", ls="--", lw=1, label="여기서 자르면 4무리 (선 아래 색이 같은 고객끼리)")
    ax.set_ylabel("합칠 때 늘어나는 거리 (Ward)")
    ax.set_title("Hierarchical (Ward): 가장 가까운 두 무리를 하나씩 합친다\n(고객 12명, 입력 6개 표준화, 아래에서 위로 11번 합침)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "arch_dbscan_hierarchical.png")


def main() -> None:
    global REJECT_ID, APPROVE_ID
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    clus = load_artifact("clustering.joblib")
    m = load_artifact("model.joblib")
    REJECT_ID, APPROVE_ID = m["cases"]["reject"], m["cases"]["approve"]  # analysis_shap.py가 고른 고객
    tee = Tee("architecture")
    setup_korean_font()
    rf, base = m["model"], m["base_value"]
    _, test = train_test_split(df, test_size=0.2, stratify=df["is_overdue"], random_state=RANDOM_STATE)
    X = clus["scaler"].transform(df[FEATURES])
    pipeline(df, clus, m, base, len(test))
    kmeans_steps(X, clus["pca"])
    pca_demo(df, clus)
    forest_demo(df, rf, test)
    shap_steps(df, rf, base)
    density_and_tree(df, clus)
    tee.close()


if __name__ == "__main__":
    main()
