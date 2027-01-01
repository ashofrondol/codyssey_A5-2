"""두 분석 스크립트(analysis_clustering, analysis_shap)와 app.py가 함께 쓰는 설정과 도구."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.text
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # 저장소 맨 위 (이 파일은 src/ 안에 있다)
DATA_PATH = ROOT / "finance_data.csv"
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts"  # 학습한 모델과 군집 결과 (다시 만들 수 있으므로 git에서 제외)

RANDOM_STATE = 42

# 입력 변수 6개. credit_score와 is_overdue는 타겟이라 넣지 않는다.
FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
TARGETS = ["credit_score", "is_overdue"]

# 그림과 리포트에 쓰는 한글 이름
KOR = {
    "age": "나이",
    "annual_income": "연소득(만원)",
    "spending_score": "소비 점수",
    "debt_ratio": "부채 비율",
    "credit_card_count": "신용카드 수",
    "overdue_count_6m": "6개월 연체 횟수",
    "credit_score": "신용 점수",
    "is_overdue": "실제 연체율",
}


def setup_korean_font() -> None:
    """한글 글꼴을 고르고, 마이너스 기호가 네모로 깨지지 않게 한다."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        sys.exit("finance_data.csv가 없습니다. 저장소 맨 위 폴더에서 먼저 `uv run python src/data_gen.py`를 실행하세요.")
    return pd.read_csv(DATA_PATH)


ARTIFACT_MAKER = {"clustering.joblib": "steps/analysis_clustering.py", "model.joblib": "steps/analysis_shap.py"}


def load_artifact(name: str) -> dict:
    """artifacts/의 학습 결과를 읽는다. 없으면 어떤 스크립트를 먼저 돌려야 하는지 알려 주고 끝낸다.

    artifacts/는 git에 올리지 않으므로, 새로 받은 저장소에서 순서를 건너뛰면 여기서 멈춘다.
    각 스크립트는 입력을 모두 읽은 뒤에 로그 파일(Tee)을 만든다. 그래서 여기서 멈춰도 기존 로그가 지워지지 않는다.
    """
    import joblib

    path = ARTIFACT_DIR / name
    if not path.exists():
        sys.exit(f"artifacts/{name}이 없습니다. 저장소 맨 위 폴더에서 먼저 "
                 f"`uv run python src/{ARTIFACT_MAKER[name]}`를 실행하세요.")
    return joblib.load(path)


class Tee:
    """print 출력을 화면과 logs/<name>.log에 동시에 쓴다."""

    def __init__(self, name: str):
        LOG_DIR.mkdir(exist_ok=True)
        self.file = open(LOG_DIR / f"{name}.log", "w", encoding="utf-8")
        self.stdout = sys.stdout
        sys.stdout = self

    def write(self, s: str) -> None:
        self.stdout.write(s)
        self.file.write(s)

    def flush(self) -> None:
        self.stdout.flush()
        self.file.flush()

    def close(self) -> None:
        sys.stdout = self.stdout
        self.file.close()


EN_TO_KO = {"Feature value": "변수 값", "High": "큼", "Low": "작음", "base value": "기준값",
            "higher": "올림", "lower": "내림"}
MINUS = "\u2212"  # 수식 마이너스 기호


def waterfall_value_labels(fig, feature_names: list[str], values) -> None:
    """shap Waterfall의 막대 숫자를 소수 셋째 자리로 다시 쓴다.

    shap은 기여를 소수 둘째 자리까지 줄이고 끝의 0을 지워서, +0.0015 같은 작은 값이 '+0'으로 보인다.
    막대 글자의 y 위치(행 번호)와 같은 행의 눈금 이름("값 = 변수 이름")을 맞춰 실제 SHAP 값을 찾는다.
    """
    lookup = dict(zip(feature_names, values))
    for ax in fig.axes:
        rows = {int(round(y)): lb.get_text().split(" = ")[-1].strip()
                for y, lb in zip(ax.get_yticks(), ax.get_yticklabels()) if " = " in lb.get_text()}
        for t in ax.texts:
            s = t.get_text().replace(MINUS, "-")
            name = rows.get(int(round(t.get_position()[1])))
            if name in lookup and s[:1] in "+-" and s[1:2].isdigit():
                t.set_text(f"{lookup[name]:+.3f}")


def force_plot_png(base: float, values, data, feature_names: list[str]):
    """Force Plot을 matplotlib 그림으로 그린다. 정수는 정수로(2.0 -> 2) 보이게 하고,
    기준값 표시선이 눈금 숫자(0.5)를 가로지르지 않도록 눈금 아래에서 멈춘다."""
    import numpy as np
    import shap

    shown = np.array([f"{v:g}" for v in data], dtype=object)
    shap.force_plot(base, values, shown, feature_names=feature_names, matplotlib=True, show=False,
                    figsize=(14, 3), text_rotation=15)
    fig = plt.gcf()
    ax = fig.axes[0]
    top = ax.get_ylim()[1]
    for line in ax.lines:
        y = line.get_ydata()
        if len(y) == 2 and y[0] > 0 and y[1] > top:  # 기준값 위치에 그어진 짧은 선
            line.set_ydata([y[0], top])
    return fig


def tidy_text(fig) -> None:
    """그림 속 글자 정리."""
    # shap 그림은 눈금과 글자에 수식 마이너스(U+2212)를 직접 쓴다. AppleGothic에는 이 글자가 없어
    # 네모로 깨지므로 저장 직전에 일반 하이픈으로 바꾼다. shap의 영어 안내 글자도 한국어로 바꾼다.
    fig.canvas.draw()
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text()
        if MINUS in s:
            t.set_text(s.replace(MINUS, "-"))
        if s in EN_TO_KO:
            t.set_text(EN_TO_KO[s])
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [lb.get_text() for lb in axis.get_ticklabels()]
            if any(MINUS in lb or lb in EN_TO_KO for lb in labels):
                axis.set_major_locator(matplotlib.ticker.FixedLocator(axis.get_ticklocs()))
                axis.set_major_formatter(matplotlib.ticker.FixedFormatter(
                    [EN_TO_KO.get(lb, lb).replace(MINUS, "-") for lb in labels]))


def save_fig(fig, name: str) -> Path:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    tidy_text(fig)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  그림 저장: figures/{name}")
    return path
