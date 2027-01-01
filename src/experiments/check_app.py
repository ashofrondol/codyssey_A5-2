"""보너스 1 대시보드(app.py)를 브라우저 없이 실행해 보는 점검 스크립트.

실행: uv run python src/experiments/check_app.py   (analysis_clustering.py, analysis_shap.py를 먼저 실행)
결과: logs/check_app.log
Streamlit의 AppTest로 app.py를 실제로 돌리고, 입력을 바꿨을 때 확률과 설명이 바뀌는지 확인한다.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common.py를 부른다
from common import ROOT, Tee, load_artifact

APP_PATH = ROOT / "src" / "app.py"

SCENARIOS = [  # (이름, {슬라이더/입력 이름: 값})
    ("기본값 (나이 40, 소득 5000, 부채 0.5, 연체 0회)", {}),
    ("연체 2회로 변경", {"6개월 연체 횟수": 2}),
    ("연체 2회 + 소득 2500 + 부채 0.9", {"6개월 연체 횟수": 2, "연소득(만원)": 2500, "부채 비율": 0.9}),
]


def main() -> None:
    load_artifact("clustering.joblib")  # app.py가 읽는 두 파일이 있는지 먼저 확인 (없으면 안내 후 종료)
    load_artifact("model.joblib")
    tee = Tee("check_app")
    for name, changes in SCENARIOS:
        at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
        widgets = {w.label: w for w in list(at.sidebar.slider) + list(at.sidebar.number_input)}
        for label, v in changes.items():
            widgets[label].set_value(v)
        at.run()
        assert not at.exception, at.exception
        print(f"[{name}]")
        for m in at.metric:
            print(f"  {m.label}: {m.value}")
        print("  " + at.markdown[0].value.replace("\n", "\n  "))
        print(f"  그림(Waterfall) {len(at.get('image'))}개 표시\n")
    print("app.py 점검 완료: 3가지 입력 모두 예외 없이 실행됨")
    tee.close()


if __name__ == "__main__":
    main()
