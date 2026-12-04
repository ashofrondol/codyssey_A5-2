"""실제 프레임워크와 비교: 라이브러리 안에서 일어나는 일, 직접 구현과의 차이, 다른 라이브러리와의 차이.

실행: uv run --with xgboost --with lightgbm python src/framework_compare.py
      (analysis_clustering.py, analysis_shap.py를 먼저 실행해야 한다)
      xgboost, lightgbm은 비교용이라 pyproject.toml에 넣지 않았다. `--with`는 이번 실행에만 잠깐 설치한다.
      두 라이브러리가 없으면 그 부분만 건너뛴다.
결과: logs/framework_compare.log, figures/framework_*.png
"""
from __future__ import annotations

import importlib
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import adjusted_rand_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from common import (ARTIFACT_DIR, FEATURES, KOR, RANDOM_STATE, Tee, load_data,
                    save_fig, setup_korean_font)
from simple_kmeans import simple_kmeans

TOP3 = ["annual_income", "overdue_count_6m", "debt_ratio"]
KERNEL_N = 20  # KernelExplainer로 설명할 고객 수 (느려서 일부만)
KERNEL_BG = 100  # KernelExplainer 배경 데이터 수


def timed(fn, repeat: int = 1):
    """fn을 repeat번 실행해 (마지막 결과, 가장 빠른 시간) 반환."""
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def kmeans_compare(X: np.ndarray, final: KMeans) -> pd.DataFrame:
    print("[1] K-Means: 직접 구현(NumPy 30줄) vs scikit-learn")
    print(f"  데이터: 표준화한 {len(X):,}명 × {X.shape[1]}개, K = {final.n_clusters}. 기준 = 분석에 쓴 sklearn 결과 "
          f"(k-means++, n_init=10, lloyd) inertia {final.inertia_:,.1f}")
    rows = []
    own = []
    for seed in range(10):
        r, t = timed(lambda: simple_kmeans(X, 4, seed=seed))
        own.append((seed, r, t))
    inert = np.array([r["inertia"] for _, r, _ in own])
    best_seed, best, _ = min(own, key=lambda z: z[1]["inertia"])
    print(f"  직접 구현 (무작위 시작 1번) seed 0~9: inertia 최소 {inert.min():,.1f} / 평균 {inert.mean():,.1f} / 최대 {inert.max():,.1f}, "
          f"반복 {min(r['n_iter'] for _, r, _ in own)}~{max(r['n_iter'] for _, r, _ in own)}회, "
          f"시간 {np.mean([t for *_, t in own]):.2f}초/회")
    print("    seed별 inertia: " + ", ".join(f"{s}:{r['inertia']:,.0f}" for s, r, _ in own))
    rows.append({"방법": "직접 구현 (무작위 시작, 1번)", "inertia": inert.mean(), "inertia 범위": f"{inert.min():,.0f}~{inert.max():,.0f}",
                 "반복": f"{min(r['n_iter'] for _, r, _ in own)}~{max(r['n_iter'] for _, r, _ in own)}",
                 "시간(초)": np.mean([t for *_, t in own]), "ARI": np.mean([adjusted_rand_score(final.labels_, r["labels"]) for _, r, _ in own])})
    own10 = sum(t for *_, t in own)
    rows.append({"방법": "직접 구현 × 10번 중 최선", "inertia": best["inertia"], "inertia 범위": "-",
                 "반복": str(best["n_iter"]), "시간(초)": own10, "ARI": adjusted_rand_score(final.labels_, best["labels"])})
    configs = [
        ("sklearn 무작위 시작, n_init=1", dict(init="random", n_init=1)),
        ("sklearn k-means++, n_init=1", dict(init="k-means++", n_init=1)),
        ("sklearn k-means++, n_init=10, lloyd (분석에 씀)", dict(init="k-means++", n_init=10, algorithm="lloyd")),
        ("sklearn k-means++, n_init=10, elkan", dict(init="k-means++", n_init=10, algorithm="elkan")),
    ]
    for name, kw in configs:
        res = []
        for seed in range(10) if kw["n_init"] == 1 else [RANDOM_STATE]:
            km, t = timed(lambda: KMeans(n_clusters=4, random_state=seed, **kw).fit(X), repeat=1 if kw["n_init"] == 1 else 3)
            res.append((km, t))
        iv = np.array([k.inertia_ for k, _ in res])
        rng_s = f"{iv.min():,.0f}~{iv.max():,.0f}" if len(res) > 1 else "-"
        rows.append({"방법": name + (" (seed 0~9 평균)" if len(res) > 1 else ""), "inertia": iv.mean(), "inertia 범위": rng_s,
                     "반복": f"{min(k.n_iter_ for k, _ in res)}~{max(k.n_iter_ for k, _ in res)}" if len(res) > 1 else str(res[0][0].n_iter_),
                     "시간(초)": np.mean([t for _, t in res]),
                     "ARI": np.mean([adjusted_rand_score(final.labels_, k.labels_) for k, _ in res])})
    tbl = pd.DataFrame(rows)
    print("  " + tbl.round({"inertia": 1, "시간(초)": 3, "ARI": 3}).to_string(index=False).replace("\n", "\n  "))
    print("  ARI = 분석에 쓴 군집과 얼마나 같은 나눔인가 (1이면 똑같음, 군집 번호가 달라도 상관없음)")
    same = np.isclose(best["inertia"], final.inertia_, rtol=1e-6)
    print(f"  직접 구현 10번 중 최선과 sklearn 최종 결과: inertia 차이 {best['inertia'] - final.inertia_:+.3f}, "
          f"같은 해{'이다' if same else '는 아니다'} (ARI {adjusted_rand_score(final.labels_, best['labels']):.4f})")
    return tbl


def shap_compare(model, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    print(f"\n[2] SHAP 계산 방법: TreeExplainer(나무 길 따라 정확) vs KernelExplainer(표본 근사), 고객 {KERNEL_N}명")
    rng = np.random.default_rng(RANDOM_STATE)
    ids = [861, 6163] + [i for i in rng.choice(test.index.to_numpy(), KERNEL_N * 2, replace=False) if i not in (861, 6163)][: KERNEL_N - 2]
    X = test.loc[ids, FEATURES]
    bg = train[FEATURES].sample(KERNEL_BG, random_state=RANDOM_STATE)

    def pos(v):
        return v[:, :, 1] if v.ndim == 3 else v

    f = lambda a: model.predict_proba(pd.DataFrame(a, columns=FEATURES))[:, 1]
    tp, t_tp = timed(lambda: pos(shap.TreeExplainer(model)(X).values))
    ti_ex = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional", model_output="probability")
    ti, t_ti = timed(lambda: pos(ti_ex(X).values))
    k_ex = shap.KernelExplainer(f, bg.values)
    kv, t_k = timed(lambda: np.array(k_ex.shap_values(X.values, nsamples="auto", silent=True)))
    p = model.predict_proba(X)[:, 1]
    add = {
        "Tree (path, 분석에 씀)": np.abs(shap.TreeExplainer(model).expected_value[1] + tp.sum(1) - p).max(),
        "Tree (interventional, 배경 100명)": np.abs(np.ravel(ti_ex.expected_value)[-1] + ti.sum(1) - p).max(),
        "Kernel (배경 100명)": np.abs(k_ex.expected_value + kv.sum(1) - p).max(),
    }
    rows = [
        ("Tree (path, 분석에 씀)", t_tp, tp), ("Tree (interventional, 배경 100명)", t_ti, ti), ("Kernel (배경 100명)", t_k, kv)]
    out = []
    for name, t, v in rows:
        out.append({"방법": name, "고객 1명당 시간(초)": t / len(X), "덧셈 검산 최대 오차": add[name],
                    "Tree(interventional)과 최대 차이": np.abs(v - ti).max(),
                    "평균 차이": np.abs(v - ti).mean()})
    tbl = pd.DataFrame(out)
    with pd.option_context("display.float_format", "{:.2e}".format):
        print("  " + tbl.to_string(index=False).replace("\n", "\n  "))
    print(f"  Kernel이 Tree(interventional)보다 {t_k / t_ti:,.0f}배 느리다. 2,000명 전부라면 Kernel 약 {t_k / len(X) * 2000 / 60:.0f}분")
    print(f"  path와 interventional의 차이(최대 {np.abs(tp - ti).max():.3f})는 '계산 오차'가 아니라 '빠진 변수를 무엇으로 채우나'의 정의 차이다.")
    # 왜 path와 interventional이 다른가: 비교 기준이 되는 '평균 고객'이 다르다
    wt = np.where(train["is_overdue"] == 1, (train["is_overdue"] == 0).sum() / (train["is_overdue"] == 1).sum(), 1.0)
    print("  비교 기준 '평균 고객'의 차이 (path = class_weight 무게를 반영한 학습 고객, interventional = 배경 100명):")
    for ft in TOP3:
        print(f"    {KOR[ft]:<12} 무게 반영 평균 {np.average(train[ft], weights=wt):8.2f} | 배경 100명 평균 {bg[ft].mean():8.2f} | "
              f"고객 #861 {test.loc[861, ft]:g}")
    print(f"  기준값: path {shap.TreeExplainer(model).expected_value[1]:.4f} vs interventional {np.ravel(ti_ex.expected_value)[-1]:.4f}")
    i861 = ids.index(861)
    print("  고객 #861의 SHAP (path / interventional / kernel):")
    for j, ft in enumerate(FEATURES):
        print(f"    {KOR[ft]:<12} {tp[i861, j]:+.4f} / {ti[i861, j]:+.4f} / {kv[i861, j]:+.4f}")
    return {"tbl": tbl, "ids": ids, "tp": tp, "ti": ti, "kv": kv}


def boosting_compare(rf: RandomForestClassifier, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    print("\n[3] 같은 데이터, 다른 나무 모델: Random Forest vs Gradient Boosting (sklearn, XGBoost, LightGBM)")
    Xtr, ytr, Xte, yte = train[FEATURES], train["is_overdue"], test[FEATURES], test["is_overdue"]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    print(f"  공통: 같은 학습 8,000 / 테스트 2,000, 연체에 무게 {spw:.2f}배(정상 수 / 연체 수), 임계값 0.5, random_state 42")
    w = np.where(ytr == 1, spw, 1.0)  # GradientBoostingClassifier는 class_weight가 없어 고객별 무게로 준다
    models = {"Random Forest (분석에 씀)": lambda: RandomForestClassifier(**rf.get_params()).fit(Xtr, ytr),
              "GradientBoosting (sklearn)": lambda: GradientBoostingClassifier(
                  n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE).fit(Xtr, ytr, sample_weight=w),
              "HistGradientBoosting (sklearn)": lambda: HistGradientBoostingClassifier(
                  max_iter=300, learning_rate=0.05, max_depth=4, class_weight="balanced",
                  random_state=RANDOM_STATE).fit(Xtr, ytr)}
    versions = {"scikit-learn": sklearn.__version__}
    for lib, ctor in [("xgboost", lambda m: m.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                                             scale_pos_weight=spw, random_state=RANDOM_STATE,
                                                             n_jobs=-1, eval_metric="logloss")),
                      ("lightgbm", lambda m: m.LGBMClassifier(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05,
                                                               scale_pos_weight=spw, random_state=RANDOM_STATE,
                                                               n_jobs=-1, verbose=-1))]:
        try:
            mod = importlib.import_module(lib)
        except Exception as e:  # noqa: BLE001 - 설치 안 됨(ImportError) 또는 OpenMP 라이브러리 없음(XGBoostError, OSError)
            reason = "설치 안 됨" if isinstance(e, ImportError) else "불러오기 실패: OpenMP 실행 라이브러리(libomp)가 없음"
            print(f"  {lib}: {reason} -> 건너뜀")
            continue
        versions[lib] = mod.__version__
        models[{"xgboost": "XGBoost", "lightgbm": "LightGBM"}[lib]] = (lambda c=ctor, m=mod: c(m).fit(Xtr, ytr))
    print("  버전: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    rows = []
    for name, make in models.items():
        m, t_fit = timed(make)
        p, t_pred = timed(lambda: m.predict_proba(Xte)[:, 1], repeat=3)
        row = {"모델": name, "AUC": roc_auc_score(yte, p), "F1": f1_score(yte, p >= 0.5),
               "거절%": (p >= 0.5).mean() * 100, "학습(초)": t_fit, "예측 2,000명(초)": t_pred}
        try:
            ex = shap.TreeExplainer(m)
            sv, t_shap = timed(lambda: ex(Xte).values)
            sv = sv[:, :, 1] if sv.ndim == 3 else sv
            share = np.abs(sv).mean(0) / np.abs(sv).mean(0).sum() * 100
            row["SHAP(초)"] = t_shap
            for f in TOP3:
                row[KOR[f] + " SHAP%"] = share[FEATURES.index(f)]
            row["나머지 3개 SHAP%"] = 100 - sum(share[FEATURES.index(f)] for f in TOP3)
        except Exception as e:  # noqa: BLE001 - 지원하지 않는 모델은 표에 빈칸으로 남긴다
            print(f"  {name}: TreeExplainer 미지원 ({type(e).__name__})")
        rows.append(row)
    tbl = pd.DataFrame(rows)
    print("  " + tbl.round(4).to_string(index=False).replace("\n", "\n  "))
    print("  주의: Random Forest의 SHAP은 확률 단위, Boosting 계열은 log-odds 단위(TreeExplainer 기본)라 크기는 직접 비교하지 않고 비중(%)만 비교한다.")
    return tbl


def plot_all(km_tbl: pd.DataFrame, sh: dict, bo_tbl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    names = [n.replace("sklearn ", "sklearn\n").replace(" (seed 0~9 평균)", "\n(10번 평균)").replace(" (분석에 씀)", "\n(분석에 씀)")
             .replace("직접 구현 ", "직접 구현\n") for n in km_tbl["방법"]]
    colors = ["#edae49", "#edae49", "#2e86ab", "#2e86ab", "#d1495b", "#2e86ab"]
    ax.barh(range(len(km_tbl)), km_tbl["inertia"], color=colors)
    lo = km_tbl["inertia"].min()
    ax.set_xlim(lo * 0.995, km_tbl["inertia"].max() * 1.012)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    for i, (v, t) in enumerate(zip(km_tbl["inertia"], km_tbl["시간(초)"])):
        ax.text(v, i, f" {v:,.0f} ({t:.2f}초)", va="center", fontsize=7.5)
    ax.set_yticks(range(len(km_tbl)), names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("inertia (작을수록 중심에 촘촘, x축 일부만 표시)")
    ax.set_title("① K-Means: 직접 구현 vs sklearn")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    ti, kv, tp = sh["ti"].ravel(), sh["kv"].ravel(), sh["tp"].ravel()
    lim = [min(ti.min(), kv.min(), tp.min()) - 0.02, max(ti.max(), kv.max(), tp.max()) + 0.02]
    ax.plot(lim, lim, color="gray", lw=0.8, ls="--")
    ax.scatter(ti, kv, s=16, color="#edae49", edgecolor="black", lw=0.3, label="Kernel (표본 근사)")
    ax.scatter(ti, tp, s=16, color="#2e86ab", alpha=0.7, label="Tree path (분석에 씀)")
    ax.set_xlabel("Tree interventional SHAP (정확값, 배경 100명)")
    ax.set_ylabel("다른 방법의 SHAP")
    ax.set_title(f"② SHAP: 고객 {len(sh['ids'])}명 × 변수 6개 = {ti.size}개 값")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    cols = [c for c in bo_tbl.columns if c.endswith("SHAP%")]
    bottom = np.zeros(len(bo_tbl))
    pal = ["#2e86ab", "#d1495b", "#edae49", "#bbbbbb"]
    for c, color in zip(cols, pal):
        v = bo_tbl[c].fillna(0).to_numpy()
        ax.bar(range(len(bo_tbl)), v, bottom=bottom, color=color, label=c.replace(" SHAP%", ""))
        for i, (b, x) in enumerate(zip(bottom, v)):
            if x > 4:
                ax.text(i, b + x / 2, f"{x:.0f}", ha="center", va="center", fontsize=8, color="white")
        bottom += v
    for i, a in enumerate(bo_tbl["AUC"]):
        ax.text(i, 101, f"AUC {a:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(bo_tbl)), [n.replace(" (", "\n(") for n in bo_tbl["모델"]], fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("평균 |SHAP| 비중 (%)")
    ax.set_title(f"③ 나무 모델 {len(bo_tbl)}종: 성능(AUC)과 판단 근거(SHAP 비중)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    fig.tight_layout()
    save_fig(fig, "framework_compare.png")


def main() -> None:
    tee = Tee("framework_compare")
    start = time.time()
    setup_korean_font()
    print(f"버전: shap {shap.__version__}, scikit-learn {sklearn.__version__}, numpy {np.__version__}")
    print("시간은 이 컴퓨터에서 잰 값이라 실행할 때마다 조금씩 다르다. 순위와 자릿수만 본다.\n")
    df = load_data()
    clus = joblib.load(ARTIFACT_DIR / "clustering.joblib")
    rf = joblib.load(ARTIFACT_DIR / "model.joblib")["model"]
    X = clus["scaler"].transform(df[FEATURES])
    train, test = train_test_split(df, test_size=0.2, stratify=df["is_overdue"], random_state=RANDOM_STATE)
    km_tbl = kmeans_compare(X, clus["kmeans"])
    sh = shap_compare(rf, train, test)
    bo_tbl = boosting_compare(rf, train, test)
    plot_all(km_tbl, sh, bo_tbl)
    print(f"\n완료 ({time.time() - start:.0f}초)")
    tee.close()


if __name__ == "__main__":
    main()
