"""SHAP 값을 정의대로 직접 계산해 shap.TreeExplainer와 비교한다.

1. 가치 함수 v(S) = E[f(x) | x_S]: 나무마다 Lundberg 외(2020) Algorithm 1로 구한다.
   - 질문(분기) 변수가 S 안에 있으면 고객의 값대로 한쪽 가지만 따라간다.
   - S 밖이면 양쪽 가지를 다 가서, 학습 때 각 가지로 간 무게(cover)로 가중 평균한다.
     cover는 sklearn의 weighted_n_node_samples(class_weight가 반영된 무게)를 쓴다.
   - 나무 200그루의 값을 평균한다(predict_proba와 같은 방식).
2. Shapley 값: 변수 6개의 부분집합 2^6 = 64개를 모두 써서 정의식으로 계산한다.
   φ_i = Σ_{S ⊆ N∖{i}} |S|!(M−|S|−1)!/M! · [v(S ∪ {i}) − v(S)]

실행: uv run python src/experiments/shap_bruteforce.py   (analysis_shap.py를 먼저 실행해야 한다)
결과: logs/shap_bruteforce.log
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import FEATURES, KOR, Tee, load_artifact, load_data

M = len(FEATURES)


def tree_value(tree, x: np.ndarray, S: frozenset[int]) -> float:
    """나무 한 그루에서 E[f(x) | x_S] (연체 확률). Lundberg 외 2020, Algorithm 1."""
    t = tree.tree_
    left, right, feat, thr = t.children_left, t.children_right, t.feature, t.threshold
    cover = t.weighted_n_node_samples
    prob = t.value[:, 0, 1] / t.value[:, 0, :].sum(axis=1)  # 잎의 연체 확률

    def g(node: int) -> float:
        if left[node] == -1:  # 잎
            return prob[node]
        a, b = left[node], right[node]
        if feat[node] in S:  # 아는 변수: 고객의 값대로 한쪽만
            return g(a) if x[feat[node]] <= thr[node] else g(b)
        # 모르는 변수: 양쪽을 학습 때 간 무게로 가중 평균
        return (g(a) * cover[a] + g(b) * cover[b]) / cover[node]

    return g(0)


def value_function(model, x: np.ndarray) -> dict[frozenset[int], float]:
    """64개 부분집합 S마다 v(S) = 나무 200그루의 E[f(x) | x_S] 평균."""
    subsets = [frozenset(c) for r in range(M + 1) for c in combinations(range(M), r)]
    return {S: float(np.mean([tree_value(t, x, S) for t in model.estimators_])) for S in subsets}


def weight(size: int) -> Fraction:
    """크기가 size인 부분집합 S 하나에 붙는 가중치 |S|!(M−|S|−1)!/M!."""
    return Fraction(factorial(size) * factorial(M - size - 1), factorial(M))


def shapley(v: dict[frozenset[int], float]) -> np.ndarray:
    phi = np.zeros(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for r in range(M):
            for c in combinations(others, r):
                S = frozenset(c)
                phi[i] += float(weight(r)) * (v[S | {i}] - v[S])
    return phi


def main() -> None:
    df = load_data()  # 입력을 먼저 읽고, 성공한 뒤에 로그 파일을 만든다
    m = load_artifact("model.joblib")
    model = m["model"]
    reject_id, approve_id = m["cases"]["reject"], m["cases"]["approve"]  # analysis_shap.py가 고른 고객
    tee = Tee("shap_bruteforce")
    explainer = shap.TreeExplainer(model)  # 배경 데이터 없음 → tree_path_dependent

    print("[1] 크기가 |S|인 부분집합 하나의 가중치 |S|!(M−|S|−1)!/M! (M = 6)")
    total = Fraction(0)
    for r in range(M):
        n_sets = len(list(combinations(range(M - 1), r)))
        total += weight(r) * n_sets
        print(f"  |S| = {r}: 가중치 {str(weight(r)):>5s}, 부분집합 {n_sets:2d}개, 크기별 합 {weight(r) * n_sets}")
    print(f"  모든 가중치의 합 = {total}  (크기마다 합이 1/6로 같다 → 6가지 크기를 똑같이 대접)")

    for cid in (reject_id, approve_id):
        # sklearn 나무는 입력을 float32로 바꾼 뒤 분기 기준과 비교한다. 같은 방식으로 맞춰야
        # 0.22처럼 float32로 정확히 표현되지 않는 값이 기준 근처에서 다른 가지로 가지 않는다.
        x = df.loc[cid, FEATURES].to_numpy(dtype=np.float32).astype(float)
        t0 = time.time()
        v = value_function(model, x)
        phi = shapley(v)
        sec = time.time() - t0
        sv = explainer(df.loc[[cid], FEATURES]).values
        sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        base_shap = float(np.ravel(explainer.expected_value)[1]
                          if np.ndim(explainer.expected_value) else explainer.expected_value)
        p = model.predict_proba(df.loc[[cid], FEATURES])[0, 1]
        print(f"\n[2] 고객 #{cid}: v(S)를 64개 부분집합 × 나무 200그루로 계산 ({sec:.1f}초)")
        print(f"  v(∅) = {v[frozenset()]:.6f}  (TreeExplainer 기준값 {base_shap:.6f})")
        print(f"  v(전체) = {v[frozenset(range(M))]:.6f}  (predict_proba {p:.6f})")
        print(f"  {'변수':<16s}{'직접 계산':>12s}{'TreeExplainer':>15s}{'차이':>12s}")
        for j, f in enumerate(FEATURES):
            print(f"  {KOR[f]:<14s}{phi[j]:>+12.6f}{sv[j]:>+15.6f}{phi[j] - sv[j]:>12.1e}")
        print(f"  최대 차이 {np.abs(phi - sv).max():.1e}, "
              f"기준값 + 합 = {v[frozenset()] + phi.sum():.6f} = predict_proba {p:.6f}")

        if cid == reject_id:
            i = FEATURES.index("overdue_count_6m")
            others = [j for j in range(M) if j != i]
            print(f"\n[3] 고객 #{cid}의 '{KOR[FEATURES[i]]}': 다른 변수를 몇 개 알 때 넣었나(|S|)별 기여")
            print(f"  {'|S|':>4s}{'부분집합 수':>10s}{'기여 평균':>11s}{'최소':>9s}{'최대':>9s}{'가중치×개수':>12s}{'몫':>9s}")
            acc = 0.0
            for r in range(M):
                gains = [v[frozenset(c) | {i}] - v[frozenset(c)] for c in combinations(others, r)]
                share = float(weight(r)) * sum(gains)
                acc += share
                print(f"  {r:>4d}{len(gains):>10d}{np.mean(gains):>+11.4f}{min(gains):>+9.4f}{max(gains):>+9.4f}"
                      f"{str(weight(r) * len(gains)):>12s}{share:>+9.4f}")
            print(f"  몫의 합 = {acc:+.4f} = SHAP 값 {phi[i]:+.4f}")
    tee.close()


if __name__ == "__main__":
    main()
