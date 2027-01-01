"""모델 설명(XAI) 계보 그림: 이 과제가 쓴 설명 방법이 예전 방법들 사이에서 어디쯤인지 보여 준다.

데이터나 모델은 읽지 않는다. 연도와 이름은 docs/02_classifier_and_shap.md "모델 설명(XAI) 계보" 절의 표에 적은 원문(또는 참고문헌 목록)에서
확인한 것만 넣었다. 이 과제에서 실제로 계산한 방법은 굵은 글씨와 강조색(주황)으로 표시한다.

실행: uv run python src/experiments/xai_lineage.py
결과: figures/xai_lineage.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import save_fig, setup_korean_font

ACCENT = "#e07a1f"  # 이 과제에서 쓴 방법
PLAIN = "#f2f2f2"
EDGE = "#555555"

# 갈래(행): 위에서 아래로
LANES = [
    "본래 해석 가능한\n모델",
    "모델 전체의\n변수 중요도",
    "협력 게임\n(Shapley)",
    "국소 근사\n(모델 무관)",
    "기울기 기반\n(신경망)",
    "반사실·행동 제안",
]


# 열(시기): 상자는 연도 비율이 아니라 시기별 칸에 놓는다. 같은 해의 방법이 많아 비율로 놓으면 겹친다.
ERAS = [  # (칸 왼쪽 x, 칸 오른쪽 x, 이름)
    (-0.63, 0.63, "고전"),
    (0.69, 1.95, "1984"),
    (2.01, 5.91, "2001"),
    (5.97, 7.23, "2007"),
    (7.29, 8.55, "2014~2016"),
    (8.61, 11.19, "2017"),
    (11.25, 13.83, "2019~2020"),
]

# (갈래 번호, x, 이름, 한 줄 설명, 이 과제에서 썼나)
NODES = {
    "lin": (0, 0.00, "선형·로지스틱 계수", "계수 = 변수의 무게\n(연도 표시 안 함)", False),
    "cart": (0, 1.32, "CART 결정 나무", "Breiman 외 1984\n(원문 확인 못 함)", False),
    "mdi": (1, 2.64, "MDI 불순도 중요도", "feature_importances_\n(뿌리: CART의 불순도)", True),
    "perm": (1, 3.96, "Permutation 중요도", "값을 섞어 성능 하락\nBreiman 2001 §10", True),
    "pdp": (1, 5.28, "Partial Dependence", "Friedman 2001 §8.2\nDependence Plot의 뿌리", False),
    "strobl": (1, 6.60, "MDI 편향 지적", "Strobl 외 2007\n값 종류 많은 변수 우대", False),
    "mcr": (1, 11.88, "Model Class Reliance", "Fisher 외 2019", False),
    "shapley": (2, 0.00, "Shapley 값", "Shapley 1953\n(원문 확인 못 함)", False),
    "lc": (2, 2.64, "Shapley regression", "Lipovetsky &\nConklin 2001", False),
    "sk": (2, 7.92, "Shapley sampling", "Strumbelj &\nKononenko 2014", False),
    "shap": (2, 9.24, "SHAP·Kernel SHAP", "Lundberg & Lee 2017\n6가지 방법을 하나로", True),
    "tree": (2, 11.88, "Tree SHAP", "Lundberg 외 2020\n나무 길 따라 정확히", True),
    "causal": (2, 13.20, "기준 분포·인과", "Janzing 2019, Chen 2020\n인과: Heskes 2020", False),
    "lime": (3, 7.92, "LIME", "Ribeiro 외 2016\n주변에 선형 모델", False),
    "lrp": (4, 7.92, "LRP", "Bach 외 2015", False),
    "deeplift": (4, 9.24, "DeepLIFT", "Shrikumar 외 2017", False),
    "ig": (4, 10.56, "Integrated Grad.", "Sundararajan 외 2017", False),
    "cf": (5, 9.24, "반사실 설명", "Wachter 외 2017\n'소득이 ~였다면 승인'", False),
    "recourse": (5, 11.88, "Actionable Recourse", "Ustun 외 2019\n바꿀 수 있는 변수만", False),
}

EDGES = [
    ("lin", "cart"), ("cart", "mdi"), ("mdi", "perm"), ("perm", "pdp"), ("pdp", "strobl"), ("strobl", "mcr"),
    ("shapley", "lc"), ("lc", "sk"), ("sk", "shap"), ("shap", "tree"), ("tree", "causal"),
    ("lime", "shap"), ("deeplift", "shap"), ("lrp", "deeplift"), ("deeplift", "ig"),
    ("cf", "recourse"),
]

W, H = 1.24, 0.82  # 상자 크기


def main() -> None:
    setup_korean_font()
    # 굵은 글씨가 있는 글꼴 (AppleGothic은 굵게가 없다). Ubuntu에서는 NanumGothic(fonts-nanum)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [n for n in ("Apple SD Gothic Neo", "NanumGothic") if n in installed] + ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(19, 9.5))
    n = len(LANES)
    ys = {i: (n - 1 - i) * 1.25 for i in range(n)}

    # 갈래 띠와 이름
    for i, name in enumerate(LANES):
        y = ys[i]
        ax.axhspan(y - 0.6, y + 0.6, xmin=0, color="#fafafa" if i % 2 else "#f0f4f8", zorder=0)
        ax.text(-1.55, y, name, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#333333")

    centers = {}
    for key, (lane, x, title, sub, used) in NODES.items():
        y = ys[lane]
        centers[key] = (x, y)
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=ACCENT if used else PLAIN, ec=ACCENT if used else EDGE,
                                    lw=2.4 if used else 1.0, alpha=0.95 if used else 1, zorder=3))
        ax.text(x, y + 0.17, title, ha="center", va="center", fontsize=8.8,
                fontweight="bold" if used else "normal", color="white" if used else "#111111", zorder=4)
        ax.text(x, y - 0.15, sub, ha="center", va="center", fontsize=7.3, linespacing=1.15,
                color="white" if used else "#444444", zorder=4)

    for a, b in EDGES:
        (x1, y1), (x2, y2) = centers[a], centers[b]
        if abs(y1 - y2) < 1e-6:  # 같은 갈래: 상자 옆면끼리
            p1, p2 = (x1 + W / 2, y1), (x2 - W / 2, y2)
            rad = 0.0
        else:  # 다른 갈래: 위/아래 면끼리
            s = 1 if y2 > y1 else -1
            p1, p2 = (x1 + (W / 4 if x2 > x1 else 0), y1 + s * H / 2), (x2 - (W / 4 if x2 > x1 else 0), y2 - s * H / 2)
            rad = 0.15
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, color="#777777", lw=1.1,
                                     connectionstyle=f"arc3,rad={rad}", zorder=2))

    # 시기 머리글
    ytop = ys[0] + 0.6
    for x0, x1, name in ERAS:
        ax.plot([x1 + 0.025] * 2, [ys[n - 1] - 0.6, ytop], color="#dddddd", lw=0.8, zorder=1)
        ax.text((x0 + x1) / 2, ytop + 0.12, name, ha="center", va="bottom", fontsize=10, color="#444444")
    ybot = ys[n - 1] - 0.6
    ax.text(10 * 1.32 + 0.66, ybot - 0.1, "같은 갈래 안의 화살표는 시간 순서, 갈래를 건너는 화살표는 직접 이어받은 관계",
            ha="right", va="top", fontsize=8, color="#777777")

    # 범례
    ax.add_patch(FancyBboxPatch((-2.25, ys[0] + 1.0), 0.4, 0.3, boxstyle="round,pad=0.02", fc=ACCENT, ec=ACCENT))
    ax.text(-1.75, ys[0] + 1.15, "이 과제에서 직접 계산한 방법 (docs/05_frameworks.md 'SHAP 계산 방법과 중요도 방법')",
            va="center", fontsize=9.5, fontweight="bold")
    ax.set_title("모델 설명(XAI)의 계보: 계수·불순도 → 섞기 → 국소 근사 → Shapley(SHAP) → 반사실",
                 fontsize=14, fontweight="bold", pad=34)

    ax.set_xlim(-2.35, 10 * 1.32 + 0.7)
    ax.set_ylim(ybot - 0.45, ys[0] + 1.45)
    ax.axis("off")
    save_fig(fig, "xai_lineage.png")


if __name__ == "__main__":
    main()
