"""NumPy만으로 직접 만든 가장 단순한 K-Means (Lloyd 알고리즘).

scikit-learn의 KMeans와 무엇이 같고 다른지 보려고 만들었다. 실제 분석에는 쓰지 않는다.
- 시작점: 고객 K명을 무작위로 골라 중심으로 삼는다 (sklearn 기본값은 k-means++).
- 반복: (1) 모든 고객을 가장 가까운 중심에 배정 → (2) 각 무리의 평균으로 중심을 옮긴다.
- 멈춤: 배정이 더 이상 바뀌지 않으면 끝.
- 시작점을 한 번만 뽑는다 (sklearn은 n_init=10번 뽑아 가장 좋은 것을 고른다).
"""
from __future__ import annotations

import numpy as np


def simple_kmeans(X: np.ndarray, k: int, seed: int, max_iter: int = 300, keep_history: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.full(len(X), -1)
    history = []
    for it in range(1, max_iter + 1):
        # (1) 배정: 고객과 중심 사이의 거리 제곱을 한꺼번에 계산 (고객 수 × K 표)
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d2.argmin(axis=1)
        if keep_history:
            history.append((centers.copy(), new_labels.copy(), float(d2.min(axis=1).sum())))
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        # (2) 이동: 각 무리의 평균 위치로 중심을 옮긴다 (빈 무리는 그대로 둔다)
        for c in range(k):
            if (labels == c).any():
                centers[c] = X[labels == c].mean(axis=0)
    inertia = float(((X - centers[labels]) ** 2).sum())
    return {"labels": labels, "centers": centers, "inertia": inertia, "n_iter": it, "history": history}
