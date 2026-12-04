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


EN_TO_KO = {"Feature value": "변수 값", "High": "큼", "Low": "작음", "base value": "기준값"}
MINUS = "\u2212"  # 수식 마이너스 기호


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
