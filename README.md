# A5-2 : AI가 왜 그런 결정을 했는지 이유를 사람에게 설명해주게 하기

> 분야: 머신러닝 · 학습시간: 80시간 · 필수
>
> 공부 순서와 개념 정리: [STUDY.md](STUDY.md) · 발표 슬라이드: [docs/presentation.html](docs/presentation.html) (브라우저로 열기, ← → 이동, N 발표자 노트)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [결과 요약](#결과-요약)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [파일 구조](#파일-구조)
- [모델 구조와 동작 원리](#모델-구조와-동작-원리)
  - [전체 구조](#전체-구조)
  - [K-Means: 배정과 이동을 반복한다](#k-means-배정과-이동을-반복한다)
  - [PCA: 축을 돌려 퍼짐이 큰 방향을 먼저 세운다](#pca-축을-돌려-퍼짐이-큰-방향을-먼저-세운다)
  - [Random Forest: 나무 200그루의 확률을 평균한다](#random-forest-나무-200그루의-확률을-평균한다)
  - [SHAP: 기준값에서 출발해 변수 하나씩 기여를 더한다](#shap-기준값에서-출발해-변수-하나씩-기여를-더한다)
  - [모델 설명(XAI) 계보: 이 과제의 방법은 어디쯤인가](#모델-설명xai-계보-이-과제의-방법은-어디쯤인가)
  - [DBSCAN과 Hierarchical: 다른 방식으로 묶는다](#dbscan과-hierarchical-다른-방식으로-묶는다)
  - [군집의 계보 (짧게)](#군집의-계보-짧게)
- [인사이트 리포트](#인사이트-리포트)
  - [문제와 목표](#문제와-목표)
  - [데이터 준비](#데이터-준비)
  - [최적 K 선정](#최적-k-선정)
  - [군집 요약](#군집-요약)
  - [페르소나 정의](#페르소나-정의)
  - [분류 모델](#분류-모델)
  - [Global SHAP 해석](#global-shap-해석)
  - [트리 기본 중요도와 SHAP 비교](#트리-기본-중요도와-shap-비교)
  - [Local 사례 2건](#local-사례-2건)
  - [페르소나와 SHAP 잇기](#페르소나와-shap-잇기)
  - [Dependence Plot 인사이트](#dependence-plot-인사이트)
  - [실행 제언](#실행-제언)
  - [한계와 추가 실험](#한계와-추가-실험)
  - [이 과제의 한계를 푸는 후속 방법](#이-과제의-한계를-푸는-후속-방법)
  - [운영 모니터링과 재학습](#운영-모니터링과-재학습)
- [보너스 과제](#보너스-과제)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
  - [K-Means: 직접 구현 vs scikit-learn](#k-means-직접-구현-vs-scikit-learn)
  - [SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)
  - [Random Forest vs Gradient Boosting](#random-forest-vs-gradient-boosting)
- [요구 사항별 위치](#요구-사항별-위치)
- [할 일](#할-일)
- [데이터셋](#데이터셋)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [참고 자료](#참고-자료)
  - [원문 확인 표](#원문-확인-표)

## 프로젝트 개요

금융 고객 데이터(`finance_data.csv`, 10,000명)로 **"AI가 왜 이 고객의 대출을 거절했는가?"**를 사람이 읽을 수 있게 설명하는 분석 파이프라인을 만들었다. 명세의 핵심 스토리라인 세 단계를 하나로 이었다.

| 단계 | 질문 | 방법 | 결과물 |
|---|---|---|---|
| 1. 군집화 | 우리 고객은 **누구인가**? | StandardScaler → K-Means(K=4) → PCA 2차원 시각화 | [`src/analysis_clustering.py`](src/analysis_clustering.py), 페르소나 4개 |
| 2. 분류 | 대출을 **줄까 말까**? | Random Forest (class_weight, GridSearchCV) | [`src/analysis_shap.py`](src/analysis_shap.py) 앞부분, 테스트 AUC 0.942 |
| 3. 설명 | **왜** 그렇게 판정했나? | SHAP TreeExplainer: Summary, Waterfall/Force, Dependence | [`src/analysis_shap.py`](src/analysis_shap.py) 뒷부분, `figures/shap_*.png` |
| 연결 | 페르소나마다 판정 이유는? | 군집 중심에 가장 가까운 고객을 대표로 골라 Local SHAP | [페르소나와 SHAP 잇기](#페르소나와-shap-잇기) |

**한 줄 결론**: 모델은 **연소득(45%) > 6개월 연체 횟수(30%) > 부채 비율(22%)** 순으로 판정했고, 나이·소비 점수·카드 수는 합쳐 3%뿐이었다. 이 비율은 데이터 생성 규칙에서 세 변수가 신용 점수를 흔드는 크기(47 : 29 : 24)와 거의 같아서, 모델이 "진짜 규칙"을 배웠다는 것을 SHAP으로 확인할 수 있었다. 가장 위험한 페르소나는 **연체 2회 이상인 "연체 반복 고위험군"**(고객의 9.6%, 실제 연체율 38.9%)이고, 이 무리의 거절 이유는 거의 전부 연체 횟수(평균 SHAP +0.26)였다.

## 결과 요약

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 데이터 | Mission 23의 `finance_data.csv` 그대로 | 명세 코드 그대로 [`src/data_gen.py`](src/data_gen.py) 실행: 10,000행, 연체율 12.01% ([로그](logs/data_gen.log)) | ✅ |
| 군집화 입력 변수 | 타겟(신용 점수, 연체 여부) 제외 | 입력 변수 6개만 사용. 타겟은 군집을 만든 뒤 "사후 확인"에만 사용 | ✅ |
| 스케일링 | K-Means 전에 수행 | StandardScaler (모든 변수 평균 0, 표준편차 1) | ✅ |
| 최적 K | Silhouette 우선, Elbow 보조, 해석 가능성 고려 | K = 2\~10 비교. Silhouette 0.124\~0.138로 차이 작음, Elbow 꺾임 없음 → 해석 가능성으로 **K = 4** ([근거](#최적-k-선정)) | ✅ |
| PCA 시각화 | 2차원 산점도, 군집별 색, Explained Variance 표시 | PC1 17.5% + PC2 17.1% = **34.6%**를 축 이름과 제목에 표시 ([그림](figures/cluster_pca_scatter.png)) | ✅ |
| 군집 특징·페르소나 | 각 군집의 통계적 특징과 페르소나 | [군집 요약](#군집-요약) 표, [페르소나 정의](#페르소나-정의) 4개 | ✅ |
| Tree 모델 + SHAP | TreeExplainer 우선 | Random Forest + `shap.TreeExplainer` (KernelExplainer는 [비교](#실제-프레임워크와-비교)에서 속도·값 확인용으로만 씀) | ✅ |
| Summary Plot | PNG 저장 | [`figures/shap_summary.png`](figures/shap_summary.png), [`figures/shap_importance_bar.png`](figures/shap_importance_bar.png) | ✅ |
| Local 사례 | 승인·거절 각 1건, Waterfall PNG 또는 Force HTML | 거절 #861 (64.9%), 승인 #6163 (1.0%). Waterfall PNG + Force HTML·PNG 모두 저장 | ✅ |
| Dependence Plot | 1개 이상 PNG, 인사이트 2문장 이상 | 상위 2개(연소득, 연체 횟수) + 비즈니스 변수(부채 비율) = **3개**, 변수마다 인사이트 3문장 | ✅ |
| SHAP 샘플링 (권장) | 1,000\~2,000건 | 테스트 세트 2,000명 전부 | ✅ |
| 중요도 방법 비교 | (추가 분석) | 같은 모델에 MDI·Permutation·SHAP을 계산해 비교. 노이즈 변수 3개 비중 MDI 5.0% vs Permutation 0.2% vs SHAP 3.2% ([비교](#트리-기본-중요도와-shap-비교)) | ✅ |
| 운영 대응 | (추가 분석) | 드리프트 시나리오 4개로 PSI·거절 비율·AUC·SHAP 비중 경보를 시험하고 재학습 효과 확인 ([운영 모니터링](#운영-모니터링과-재학습)) | ✅ |
| 리포트 | 그래프의 비즈니스 해석, 군집별 전략 | [인사이트 리포트](#인사이트-리포트), [실행 제언](#실행-제언) | ✅ |
| 라이브러리 버전 | shap/scikit-learn 버전을 `requirements.txt`에 | shap 0.54.1, scikit-learn 1.9.1 ([`requirements.txt`](requirements.txt) 첫 줄과 본문) | ✅ |
| (보너스 1) 대시보드 | `src/app.py`, 입력 → 확률 + SHAP 설명 | Streamlit [`src/app.py`](src/app.py), 점검 [로그](logs/check_app.log) | ✅ |
| (보너스 2) 알고리즘 비교 | DBSCAN 또는 Hierarchical | 둘 다 적용, K-Means와 ARI·Silhouette 비교 ([보너스 2](#보너스-2-군집화-알고리즘-비교)) | ✅ |

**결과가 명세 예시와 다른 점**: 명세 예시는 Silhouette 0.42, PCA 두 축 73%다. 이 데이터에서는 Silhouette 0.13, PCA 두 축 34.6%가 나왔다. 계산이 틀린 것이 아니라, 데이터 생성 코드가 6개 변수를 **서로 독립적으로** 무작위 생성했기 때문이다(변수끼리 상관 최대 0.031). 원래 뭉쳐 있는 고객 무리가 없고, 정보가 6개 방향에 고르게 퍼져 있다. 자세한 분석은 [한계와 추가 실험](#한계와-추가-실험)에 있다.

## 설치 방법

Python 3.10 이상이 필요하다. 실행 확인은 Python 3.12에서 했다.

```bash
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/)를 쓰면 가상 환경 생성과 설치를 한 번에 한다(`pyproject.toml`, `uv.lock`, `.python-version` 사용).

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgl1`·`libglib2.0-0t64`는 OpenCV, `libgomp1`은 병렬 계산용이다. 대시보드는 `uv run streamlit run src/app.py` 후 Mac 브라우저에서 `http://localhost:8501`을 연다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A5-2`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 4분이었다(대부분 군집 분석 약 2.5분). `--full`은 나머지 실험까지 전체를 다시 만든다. `--serve`를 붙이면 시연 뒤 Streamlit 대시보드를 띄우고 Mac 브라우저로 `http://localhost:8501`을 연다(끝내려면 Ctrl+C).

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 명세 코드로 데이터 만들기
2. 군집 분석 (K-Means, PCA, 페르소나)
3. Random Forest와 SHAP 설명
4. 대시보드를 브라우저 없이 3가지 입력으로 점검

| 라이브러리 | 버전 (Python 3.12) | 용도 |
|---|---|---|
| scikit-learn | 1.9.1 | StandardScaler, KMeans, PCA, RandomForest, GridSearchCV, Agglomerative, DBSCAN |
| shap | 0.54.1 | TreeExplainer, Summary/Waterfall/Force/Dependence Plot |
| numpy, pandas | 2.5.5, 3.1.2 | 데이터 처리 |
| matplotlib | 3.11.2 | 그림 (한글 글꼴 AppleGothic) |
| streamlit | 1.68.0 | 보너스 1 대시보드 |

XGBoost, LightGBM 같은 외부 모델링 라이브러리는 설치하지도 실행하지도 않았다. 보너스 2의 덴드로그램 그림에만 scipy(scikit-learn을 설치할 때 함께 들어옴)를 썼다.

## 실행 방법

명세의 실행 순서(`analysis_clustering` → `analysis_shap` → README 정리)를 따른다. 코드는 모두 `src/`에 있고, 모든 명령은 **저장소 맨 위 폴더**에서 실행한다(명세 원본 그대로인 `src/data_gen.py`는 실행한 폴더에 `finance_data.csv`를 만들기 때문이다. 나머지 스크립트는 `src/common.py`의 `ROOT`로 맨 위의 `finance_data.csv`, `artifacts/`, `figures/`, `logs/`를 찾는다). pip으로 설치했다면 가상 환경을 켠 뒤 `uv run`을 빼고 실행한다.

| 순서 | 명령 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `uv run python src/data_gen.py` | 명세 코드로 `finance_data.csv` 생성 (10,000행) | `finance_data.csv` |
| 2 | `uv run python src/analysis_clustering.py` | 스케일링, K 탐색(2\~10), K-Means, PCA, 페르소나 | `logs/analysis_clustering.log`, `figures/cluster_*.png`, `figures/pca_*.png`, `artifacts/clustering.joblib` |
| 3 | `uv run python src/analysis_shap.py` | Random Forest 학습, SHAP Global·Local·Dependence, 중요도 3종 비교 | `logs/analysis_shap.log`, `figures/shap_*.png`, `figures/force_*`, `figures/importance_compare.png`, `artifacts/model.joblib` |
| 4 | `uv run python src/monitoring.py` | 드리프트 시나리오 4개로 운영 경보와 재학습 효과 시험 (약 1분) | `logs/monitoring.log`, `figures/monitoring_*.png` |
| 5 | `uv run python src/architecture.py` | 모델 구조·동작 원리 그림 6장 (약 20초) | `logs/architecture.log`, `figures/arch_*.png` |
| 6 | `uv run python src/shap_bruteforce.py` | SHAP 값을 정의대로 직접 계산(64개 묶음 × 나무 200그루)해 TreeExplainer와 비교 (약 10초) | `logs/shap_bruteforce.log` |
| 7 | `uv run python src/framework_compare.py` | 직접 구현·다른 계산 방법·Boosting과 비교 (약 30초) | `logs/framework_compare.log`, `figures/framework_compare.png` |
| 8 | `uv run python src/analysis_cluster_compare.py` | (보너스 2) Hierarchical, DBSCAN 비교 | `logs/analysis_cluster_compare.log`, `figures/compare_*.png` |
| 9 | `uv run streamlit run src/app.py` | (보너스 1) 대시보드. 브라우저에서 `http://localhost:8501` | 화면 |
| 10 | `uv run python src/check_app.py` | 브라우저 없이 `src/app.py`를 3가지 입력으로 실행해 점검 | `logs/check_app.log` |
| 11 | `uv run python src/xai_lineage.py` | 모델 설명(XAI) 계보 그림 (데이터·모델 없이 바로 실행) | `figures/xai_lineage.png` |

1단계의 출력은 `logs/data_gen.log`로 저장하려면 `uv run python src/data_gen.py | tee logs/data_gen.log`로 실행한다. 2단계는 K마다 시작점(seed)을 5번 바꿔 Silhouette을 다시 재는 안정성 확인 때문에 가장 오래 걸린다(CPU가 한가하면 1\~2분, 바쁘면 10분 이상). 3단계는 GridSearchCV(12조합 × 5겹) 때문에 1\~2분 걸린다.

**재현 방법 (Seed)**
- 데이터: 명세 코드의 `np.random.seed(42)`.
- 그 밖의 모든 난수는 `src/common.py`의 `RANDOM_STATE = 42` 하나로 고정했다: K-Means 시작점, PCA, 학습/테스트 분할, 교차 검증 분할, Random Forest, 보너스 2의 표본 추출.
- K 안정성 확인만 일부러 seed 0\~4를 쓴다.
- 같은 명령을 다시 실행하면 로그의 숫자가 그대로 나온다. "완료 (N초)"와 SHAP 계산 시간만 컴퓨터에 따라 다르다.

`artifacts/`(학습한 모델)와 `finance_data.csv`는 다시 만들 수 있으므로 git에 올리지 않는다(`.gitignore`).

## 파일 구조

```
codyssey_A5-2/
├── src/                              # 코드 (모든 명령은 저장소 맨 위에서 `uv run python src/...`)
│   ├── data_gen.py                   # 명세 코드 그대로: 실행한 폴더(맨 위)에 finance_data.csv 생성
│   ├── common.py                     # 공통 설정: 경로(ROOT = 저장소 맨 위), 변수 목록, 한글 이름, 글꼴, 로그, 그림 저장
│   ├── analysis_clustering.py        # 1단계: 스케일링 → K 선정 → K-Means → PCA → 페르소나
│   ├── analysis_shap.py              # 2·3단계: Random Forest → SHAP Global/Local/Dependence → 군집 연결
│   ├── monitoring.py                 # 운영: 드리프트 시나리오, PSI 경보, 재학습 효과
│   ├── architecture.py               # 모델 구조와 동작 원리 그림 (실제 데이터·모델)
│   ├── shap_bruteforce.py            # SHAP을 정의대로 직접 계산해 TreeExplainer와 비교
│   ├── framework_compare.py          # 직접 구현 K-Means, SHAP 계산 방법, 다른 나무 모델과 비교
│   ├── simple_kmeans.py              # NumPy로 직접 만든 K-Means (비교·그림용)
│   ├── analysis_cluster_compare.py   # 보너스 2: Hierarchical(Ward), DBSCAN vs K-Means
│   ├── app.py                        # 보너스 1: Streamlit 대시보드
│   ├── check_app.py                  # app.py 자동 점검 (Streamlit AppTest)
│   └── xai_lineage.py                # 모델 설명(XAI) 계보 그림
├── finance_data.csv                  # (git 제외) src/data_gen.py가 만든 데이터
├── figures/                      # 그림 PNG + Force Plot HTML
├── logs/                         # 실행 로그 (문서의 모든 숫자의 출처)
├── docs/presentation.html        # 발표 슬라이드 (브라우저로 열기, ← → 이동, N 발표자 노트)
├── artifacts/                    # (git 제외) clustering.joblib, model.joblib
├── pyproject.toml, uv.lock, .python-version, requirements.txt
├── README.md                     # 인사이트 리포트 (이 문서)
└── STUDY.md                      # 공부 가이드
```

명세는 노트북 또는 스크립트를 허용한다. 이전 과제들과 같이 스크립트로 만들어 `uv run` 한 줄로 처음부터 재현되게 했다. 맨 위 폴더에는 코드 없이 문서·결과·설정만 두고, 코드는 `src/`에 모았다.

## 모델 구조와 동작 원리

라이브러리 한 줄(`KMeans().fit()`, `RandomForestClassifier().fit()`, `shap.TreeExplainer()`) 안에서 실제로 무슨 계산이 일어나는지, **이 과제의 데이터와 학습한 모델로** 그렸다. 그림은 [`src/architecture.py`](src/architecture.py)가 만들고 숫자는 [`logs/architecture.log`](logs/architecture.log)에 있다.

모델마다 끝에 **원 논문에서** 칸을 두었다. 원 논문의 문장을 영어 그대로 옮기고(따옴표 안은 원문, 괄호 안은 위치), 아래에 우리말 뜻과 이 과제에서 어떻게 나타나는지를 적었다. 오래된 논문은 스캔본이라 수식 기호가 깨진 곳이 있어, 정의를 옮길 때는 기호만 표준 표기로 바꿨다.

이 과제가 **비교하거나 설명하려고** 쓴 다른 방법(k-means++, Elkan 가속, Permutation Importance, 부분 의존 그림, LIME, path·interventional, 반사실 설명)도 원 논문을 같은 형식으로 붙였다. 위치는 그 방법을 **처음 계산하거나 해석하는 절**이다. SHAP 뒤에는 [모델 설명(XAI) 계보](#모델-설명xai-계보-이-과제의-방법은-어디쯤인가), DBSCAN·Ward 뒤에는 [군집의 계보](#군집의-계보-짧게)를 두어, 각 방법이 이전 방법들 사이에서 어디쯤인지 읽으면서 바로 보게 했다. 논문마다 원문을 직접 확인했는지는 [원문 확인 표](#원문-확인-표)에, 서지는 [참고 자료](#참고-자료)에 있다.

### 전체 구조

![전체 구조](figures/arch_pipeline.png)

두 갈래다. 위는 **정답 없이** 고객을 무리로 나누고(군집화), 아래는 **정답(연체 여부)으로** 판정 규칙을 배우고 그 판정을 변수별로 쪼개 설명한다(분류 + SHAP). 두 갈래는 마지막에 "군집별 평균 SHAP"으로 만난다([페르소나와 SHAP 잇기](#페르소나와-shap-잇기)).

| 단계 | 들어가는 것 | 나오는 것 | 이 과제의 실제 값 |
|---|---|---|---|
| StandardScaler | 고객 10,000명 × 6개 | 같은 모양, 변수마다 평균 0·표준편차 1 | 연소득 5,000 ± 1,934 → 0 ± 1 |
| K-Means | 표준화된 6차원 점 10,000개 | 고객마다 군집 번호(0\~3), 중심 4개 | 40번 반복 후 멈춤, inertia 43,140 |
| PCA | 표준화된 6차원 점 | 2차원 좌표 (그림용) | 두 축 34.6% |
| Random Forest | 학습 8,000명의 6개 값 + 정답 | 나무 200그루 | 나무마다 깊이 8, 잎 평균 102개 |
| predict_proba | 고객 1명의 6개 값 | 연체 확률 | 고객 #861: 0.649 |
| TreeExplainer | 모델 + 고객 1명 | 기준값 + 변수별 기여 6개 | 0.500 + 0.149 = 0.649 |

### K-Means: 배정과 이동을 반복한다

![K-Means 반복](figures/arch_kmeans_steps.png)

[`src/simple_kmeans.py`](src/simple_kmeans.py)에 NumPy로 30줄짜리 K-Means를 직접 만들어 한 단계씩 기록했다(시작점 seed 3).

1. **시작**: 고객 4명을 무작위로 골라 중심으로 삼는다. 모든 고객을 가장 가까운 중심에 배정하면 inertia(고객과 자기 중심 사이 거리 제곱의 합) **65,479**.
2. **이동**: 무리마다 평균 위치로 중심을 옮긴다. 다시 배정하면 858명이 무리를 바꾸고 inertia **45,480** (한 번에 약 31% 감소).
3. **반복**: 5번째 배정 44,958 → 20번째 44,227 → … 바꾸는 고객이 858 → 484 → 332명 → … → 1명으로 줄어든다.
4. **멈춤**: 78번째 배정에서 무리를 바꾼 고객이 0명이 되어 끝났다. inertia **44,127**.

**숫자로 보는 핵심**: 처음 한 번의 이동에서 inertia가 약 20,000 줄고, 나머지 76번은 다 합쳐 1,353만 줄었다. 경계가 넓은 데이터(Silhouette 0.13)라 경계 고객이 몇 명씩 옆 무리로 옮겨 가며 중심이 천천히 미끄러진다. 또 이 시작점의 최종 44,127은 분석에 쓴 결과(43,140)보다 크다. **K-Means는 시작점에 따라 다른 답(지역 최소)에 멈춘다**. sklearn이 시작점을 10번 바꿔 가장 좋은 것을 고르는 이유다([실제 프레임워크와 비교](#실제-프레임워크와-비교)).

#### 원 논문에서: Lloyd (1982), "Least squares quantization in PCM"

sklearn `KMeans`가 실제로 돌리는 알고리즘(`algorithm="lloyd"`)의 출처다. 원래는 전화 음성 신호를 몇 개의 값으로 줄여 보낼 때(PCM) 오차를 가장 작게 만드는 방법을 찾은 논문이다. 1957년 Bell 연구소 내부 문서로 돌다가 1982년에 출판됐다. 1차원(전압 축)을 몇 개의 구간으로 나누고 구간마다 대표값을 하나 정하는 문제인데, **구간 = 군집, 대표값 = 중심, 잡음 전력 = inertia**로 바꿔 읽으면 K-Means와 같다. ("k-means"라는 이름은 MacQueen(1967)이 붙였다.)

> "In an optimum scheme the {q_α} will be centers of mass of the corresponding {Q_α}, (14), and the {x_α} will lie midway between adjacent {q_α}, (17)." (Section VI, p. 131)

최적인 상태에서는 두 조건이 함께 성립한다. 대표값 q는 자기 구간 Q의 **무게중심**이고(K-Means의 "이동"), 구간 경계 x는 이웃한 두 대표값의 **한가운데**에 있다. 경계가 한가운데라는 것은 모든 점이 **더 가까운 대표값 쪽**에 속한다는 뜻이다(K-Means의 "배정").

> "We continue in this way, imposing conditions (14) and (17) alternately." (Section VI, p. 132)
>
> "This step does not increase the noise" (Section VI, p. 132)

두 조건을 **번갈아** 맞추는 것이 K-Means의 반복이고, 어느 단계도 잡음(inertia)을 늘리지 않는다. 위 실험에서 inertia가 65,479 → 45,480 → 44,958 → … → 44,127로 한 번도 늘지 않은 이유다.

> "Moreover, among the stationary points there may be several local minima, only one of which is the sought absolute minimum of N(p)." (Section VI, p. 131)

두 조건을 다 만족해 더 움직이지 않는 지점(정지점)이 여러 개 있을 수 있고, 그중 하나만 진짜 최소다. 시작점 seed 3이 44,127에서 멈추고 분석 결과는 43,140인 것이 이것이다. 원 논문도 진짜 최소를 보장하는 조건은 찾지 못했다고 적었고, 그래서 sklearn은 시작점을 여러 번(`n_init=10`) 바꿔 가장 작은 것을 고른다.

sklearn이 그 "여러 번"의 시작점을 고르는 방법(k-means++)과 반복 계산을 건너뛰는 방법(Elkan)의 원 논문은, 두 방법을 실제로 돌려 비교한 [K-Means: 직접 구현 vs scikit-learn](#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)에 있다.

### PCA: 축을 돌려 퍼짐이 큰 방향을 먼저 세운다

![PCA](figures/arch_pca.png)

- **①②는 설명용 예시**다. 서로 상관이 0.73인 연소득과 신용 점수(표준화)를 그리면 점이 대각선으로 길게 퍼진다. PCA는 가장 길게 퍼진 대각선 방향(두 변수를 0.707 : 0.707로 섞은 방향)을 PC1로 세운다. 축을 돌리면 PC1 하나가 퍼짐의 **86.4%**를 담는다. 두 숫자를 하나로 줄여도 정보가 거의 안 빠진다.
- **③은 이 과제의 실제 입력 6개**다. 변수끼리 상관이 거의 0이라 어느 방향으로 돌려도 퍼짐이 고르다: 17.5, 17.1, 16.7, 16.5, 16.2, 16.0%. 모두 1/6 = 16.7% 근처다. 그래서 2차원 그림이 34.6%만 보여 주고, 군집이 겹쳐 보인다([군집 요약](#군집-요약)).

#### 원 논문에서: Pearson (1901), "On lines and planes of closest fit to systems of points in space"

PCA의 출발점이 된 논문이다. 점들에 "가장 잘 맞는" 직선이나 평면을 찾는 문제로 시작한다.

> "Of course the term "best fit" is really arbitrary; but a good fit will clearly be obtained if we make the sum of the squares of the perpendiculars from the system of points upon the line or plane a minimum." (p. 560)

"가장 잘 맞는다"를 **점에서 직선까지 수직 거리의 제곱 합이 가장 작다**로 정했다. 보통의 회귀(y를 x로 예측)는 세로 거리만 재서 y만 특별 취급하지만, 이 방법은 두 변수를 대등하게 본다. 점에서 중심까지 거리의 제곱 = (직선 방향 성분)² + (수직 거리)²이고 왼쪽은 고정이므로, 수직 거리 합을 줄이는 것은 **직선 방향으로 펼쳐진 퍼짐(분산)을 키우는 것**과 같다. 오늘날 "분산이 가장 큰 방향"이라는 설명과 같은 말이다.

> "Thus the best-fitting straight line for the system of points coincides in direction with the major axis of the correlation ellipse" (p. 565)

가장 잘 맞는 직선은 점구름이 만드는 타원의 **긴 축** 방향이다. ①에서 상관 0.73인 점구름이 대각선으로 길쭉하게 퍼지고, PC1이 그 긴 대각선을 따라가는 것이 이것이다.

> "Physically the axes of the correlation type-ellipse are the directions of independent or uncorrelated variation." (p. 566)

타원의 축들은 서로 **상관없이** 움직이는 방향이다. 그래서 PCA로 돌린 축(PC1, PC2, …)끼리는 상관이 0이다. 거꾸로, ③처럼 원래 입력 6개가 이미 서로 상관이 거의 없으면 돌려도 새로 얻을 것이 없어 퍼짐이 16\~17.5%로 고르게 나뉜다. ("주성분(principal component)"이라는 이름과 분산을 최대로 하는 정식화는 Hotelling(1933)이 붙였다.)

### Random Forest: 나무 200그루의 확률을 평균한다

![Random Forest](figures/arch_random_forest.png)

- **나무 한 그루 = 예/아니요 질문의 사다리**. 첫 번째 나무의 맨 위 질문은 "연소득 ≤ 4,442.5만원?"이다. "예"로 가면 연체 무게 비율이 0.5 → 0.71로, "아니요"로 가면 0.19로 갈린다. 지니 불순도(섞인 정도, 0.5면 반반) 0.5가 한 번의 질문으로 0.41과 0.31로 줄었다. 나무는 이런 질문을 깊이 8까지(잎 116개) 반복한다.
- **나무마다 다르게 만드는 두 장치**: (1) 학습 고객 8,000명을 복원 추출로 다시 뽑아 나무마다 조금씩 다른 데이터로 학습하고, (2) 질문할 때마다 변수 6개 중 √6 ≈ 2개만 후보로 본다. 그래서 200그루의 맨 위 질문이 연소득 64그루, 연체 횟수 63그루, 부채 비율 39그루, 소비 점수 16그루, 나이 14그루, 카드 수 4그루로 나뉜다. 첫 번째 나무 2층에 "나이 ≤ 45.5?"가 나온 것도 후보가 2개뿐이라서다. 이런 우연한 질문은 200그루를 평균하면서 묻힌다.
- **최종 확률 = 200그루의 확률 평균**. 고객 #861에게 200그루가 낸 연체 확률은 0.000에서 1.000까지 흩어지고, 150그루가 0.5 이상이라고 답했다. 평균 **0.6494**가 `predict_proba`의 값과 정확히 같다. 한 그루는 틀려도 다수가 맞으면 평균이 맞는다.

#### 원 논문에서: Breiman (2001), "Random Forests"

> "A random forest is a classifier consisting of a collection of tree-structured classifiers {h(x,Θ_k), k=1, ...} where the {Θ_k} are independent identically distributed random vectors and each tree casts a unit vote for the most popular class at input x." (Definition 1.1)

랜덤 포레스트는 나무 여러 그루의 모음이고, Θ_k는 나무 k를 만들 때 쓴 **무작위성**(어떤 고객을 뽑았는지, 어떤 변수를 후보로 봤는지)이다. 나무마다 서로 독립인 무작위성으로 만든다. 원 논문은 나무마다 **1표씩 다수결**로 정하지만, sklearn은 나무마다 낸 **확률을 평균**한다. 위에서 200그루 확률의 평균 0.6494가 `predict_proba`와 정확히 같았던 것이 이 방식이다.

> "Each new training set is drawn, with replacement, from the original training set. Then a tree is grown on the new training set using random feature selection. The trees grown are not pruned." (Section 3.1)

두 가지 무작위성을 함께 쓴다. 학습 데이터를 **복원 추출**로 다시 뽑고(bagging), 그 데이터로 나무를 키울 때 **변수를 무작위로** 고른다. 원 논문은 나무를 가지치기 없이 끝까지 키웠지만, 이 과제는 GridSearchCV로 고른 **깊이 8, 잎 10명 이상**으로 제한했다. 다른 점이다.

> "The simplest random forest with random features is formed by selecting at random, at each node, a small group of input variables to split on." (Section 4)

질문(가지)마다 변수 몇 개만 무작위로 후보로 본다. Breiman은 후보 수 F로 1과 int(log₂M + 1)을 써 봤다. 변수 M = 6이면 3개다. sklearn의 기본값은 √M이라 이 과제는 int(√6) = 2개를 본다.

> "This result explains why random forests do not overfit as more trees are added, but produce a limiting value of the generalization error." (Section 2.1)

나무 수를 늘리면 오차가 한 값으로 **수렴**할 뿐 과적합으로 나빠지지 않는다. 그래서 나무 수(200)는 "많을수록 안전하고 시간만 더 든다"는 설정이다.

> "It shows that the two ingredients involved in the generalization error for random forests are the strength of the individual classifiers in the forest, and the correlation between them in terms of the raw margin functions." (Section 2.2, Theorem 2.3 다음)

정리 2.3의 오차 상한 PE* ≤ ρ̄(1 − s²)/s²에서 s는 나무 하나하나가 얼마나 잘 맞히는지(강도), ρ̄는 나무끼리 얼마나 닮았는지(평균 상관)다. 나무가 **서로 덜 닮을수록** 오차 상한이 내려간다. 변수 후보를 2개로 줄인 덕분에 200그루의 맨 위 질문이 연소득 64, 연체 횟수 63, 부채 비율 39, … 로 나뉜 것이 나무끼리의 상관을 낮추는 장치다.

같은 논문 10절은 "숲은 들여다볼 수 없다"고 인정하고, 숲이 어떤 변수에 기댔는지 재는 방법(Permutation Importance)도 냈다. 이 과제가 그 방법을 실제로 계산한 [트리 기본 중요도와 SHAP 비교](#원-논문에서-breiman-2001-10절-strobl-외-2007)에 옮겨 두었다.

### SHAP: 기준값에서 출발해 변수 하나씩 기여를 더한다

![SHAP 덧셈](figures/arch_shap_steps.png)

**거절 고객 #861**: 기준값 0.500 + 연체 횟수(2회) +0.338 + 부채 비율(0.49) −0.096 + 연소득(4,632) −0.085 + 카드 수 −0.010 + 나이 +0.002 + 소비 점수 +0.001 = **0.649**. `predict_proba`와 같다.

**승인 고객 #6163**: 기준값 0.500 − 0.181(연체 0회) − 0.154(부채 0.22) − 0.150(연소득 4,920) − 0.005 − 0.001 + 0.001 = **0.010**.

TreeExplainer는 나무마다 "이 변수를 모르면 어느 가지로 갈지"를 학습 때 각 가지로 간 고객 비율로 나눠 계산한다. 변수 6개의 모든 조합(2⁶ = 64가지)을 하나씩 돌리지 않고 나무 길을 따라가며 한 번에 정확한 값을 얻는다([STUDY 7단계](STUDY.md#7단계-shap의-아이디어--공을-나누는-방법)의 상금 나누기와 같은 값).

#### 원 논문에서: Lundberg & Lee (2017), Lundberg 외 (2020)

> "Additive feature attribution methods have an explanation model that is a linear function of binary variables: g(z′) = φ₀ + Σᵢ₌₁ᴹ φᵢz′ᵢ" (Lundberg & Lee 2017, Section 2, Definition 1)

설명을 **덧셈 하나**로 쓴다. z′ᵢ는 변수 i를 "안다(1) / 모른다(0)", φ₀는 아무것도 모를 때의 값(기준값 0.500), φᵢ는 변수 i의 기여다. 위 그림의 막대 하나하나가 φᵢ다.

> "The explanation model g(x′) matches the original model f(x) when x = hx(x′)." (Section 3, Property 1 (Local accuracy))

모든 변수를 알 때의 설명 합은 **모델의 실제 출력과 같아야 한다**. 고객 #861의 0.500 + 0.149 = 0.649가 `predict_proba`와 같은 것이 이 성질이다. 나머지 두 성질은 **missingness**(없는 변수의 기여는 0)와 **consistency**(모델이 어떤 변수에 더 기대도록 바뀌면 그 변수의 기여는 줄지 않는다)다.

> "Theorem 1 Only one possible explanation model g follows Definition 1 and satisfies Properties 1, 2, and 3" (Section 3)

이 세 성질을 모두 지키는 덧셈 설명은 **하나뿐**이고, 그것이 게임 이론의 Shapley 값이다(변수를 넣는 모든 순서에 대해 그 변수가 더한 몫을 평균한 값, [STUDY 7단계](STUDY.md#7단계-shap의-아이디어--공을-나누는-방법)의 상금 나누기).

> "These are the Shapley values of a conditional expectation function of the original model" (Section 4), 여기서 fx(z′) = f(hx(z′)) = E[f(z) | z_S]

"변수를 모른다"를 **그 변수에 대해 평균을 낸다**로 정의한다. 아는 변수 S만 고정하고 나머지는 평균한 예측값이 E[f(z) | z_S]다.

> "Algorithm 1 finds E[f(x) | xS] by recursively following the decision path for x if the split feature is in S, and taking the weighted average of both branches if the split feature is not in S." (Lundberg 외 2020, Methods 10.1.1)

나무에서 이 평균을 내는 방법이다. 아는 변수로 묻는 가지는 고객의 값대로 따라가고, **모르는 변수로 묻는 가지는 양쪽을 다 가서** 학습 때 각 가지로 간 고객 비율(cover)로 가중 평균한다. 이 과제는 `shap.TreeExplainer(model)`처럼 배경 데이터를 주지 않으므로 shap이 바로 이 방식(`tree_path_dependent`)을 쓴다.

> "Letting T be the number of trees, D the maximum depth of any tree, and L the number of leaves, Tree SHAP has worst case complexity of O(TLD2). This represents an exponential complexity improvement over previous exact Shapley methods, which would have a complexity of O(TLM2M), where M is the number of input features." (Lundberg 외 2020, Methods 10.1)

Shapley 값을 정의대로 구하면 변수 조합 2ᴹ개를 모두 돌아야 하지만, 나무 길을 따라가며 계산하면 변수 수 M이 지수로 들어가지 않는다. 이 과제에 넣으면 T = 200, L ≈ 102, D = 8, M = 6이라 TLD² ≈ 131만, TLM2ᴹ ≈ 783만으로 약 6배 차이다. 변수가 6개뿐이라 차이가 작지만, 변수가 30개면 M2ᴹ/D² ≈ 5억 배가 된다.

#### 직접 계산해 보기: SHAP 값 하나는 어떻게 나오나

위의 덧셈은 결과다. 숫자 하나(예: 연체 횟수 +0.338)가 어떻게 나오는지 정의대로 직접 계산해 TreeExplainer와 비교했다([`src/shap_bruteforce.py`](src/shap_bruteforce.py), [`logs/shap_bruteforce.log`](logs/shap_bruteforce.log)).

**1단계. 가치 함수 v(S)**: 변수 묶음 S만 알 때의 예측이다. v(S) = E[f(x) | x_S]. 나무 한 그루에서는 위 원 논문 발췌의 Algorithm 1대로 구한다. 질문 변수가 S 안에 있으면 고객의 값대로 한쪽 가지로 가고, S 밖이면 양쪽 가지를 다 가서 학습 때 각 가지로 간 무게(sklearn `weighted_n_node_samples`, `class_weight` 반영)로 가중 평균한다. 나무 200그루의 값을 평균하면 모델의 v(S)다. 변수 6개라 S는 2⁶ = 64가지다.
- 아무것도 모를 때 v(∅) = **0.499863** = TreeExplainer 기준값
- 다 알 때 v(전체) = predict_proba (고객 #861: **0.649352**)

**2단계. Shapley 공식**: 변수 i의 SHAP 값은 "i를 넣었을 때 늘어난 만큼" v(S ∪ {i}) − v(S)를, i를 뺀 모든 묶음 S에 대해 가중 평균한 것이다.

> φᵢ = Σ_{S ⊆ N∖{i}} |S|! (M − |S| − 1)! / M! × [v(S ∪ {i}) − v(S)]

가중치는 **변수 6개를 넣는 순서 6! = 720가지 중, i 바로 앞까지 정확히 S의 변수들이 들어와 있는 순서의 비율**이다. S 안의 순서가 |S|!가지, i 뒤의 순서가 (M − |S| − 1)!가지라서 이 식이 나온다. 그래서 SHAP은 "720가지 순서마다 i가 더한 몫의 평균"이고, [STUDY 7단계](STUDY.md#7단계-shap의-아이디어--공을-나누는-방법)의 상금 나누기와 같은 계산이다.

| i 앞에 있는 변수 수 \|S\| | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 묶음 하나의 가중치 | 1/6 | 1/30 | 1/60 | 1/60 | 1/30 | 1/6 |
| 그런 묶음의 수 | 1 | 5 | 10 | 10 | 5 | 1 |
| 크기별 가중치 합 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 |

묶음 하나의 가중치는 다르지만 **크기마다 합은 1/6로 같다**. "아무것도 모를 때 넣기"와 "나머지를 다 알 때 넣기"를 똑같이 대접한다.

**고객 #861의 연체 횟수(+0.338)를 크기별로 쪼개면** (로그 [3])

| \|S\| | 묶음 수 | 넣었을 때 늘어난 확률 (평균) | 범위 | 크기별 몫 (1/6 × 평균) |
|---|---|---|---|---|
| 0 | 1 | +0.253 | +0.253 | +0.042 |
| 1 | 5 | +0.282 | +0.250 \~ +0.341 | +0.047 |
| 2 | 10 | +0.315 | +0.252 \~ +0.425 | +0.053 |
| 3 | 10 | +0.351 | +0.259 \~ +0.435 | +0.059 |
| 4 | 5 | +0.391 | +0.317 \~ +0.445 | +0.065 |
| 5 | 1 | +0.435 | +0.435 | +0.073 |
| 합 | 32 | | | **+0.338** |

연체 횟수를 아무것도 모를 때 넣으면 +0.253, 나머지 5개를 다 알 때 넣으면 +0.435다. **다른 변수를 많이 알수록 연체 횟수의 효과가 커진다**. 연체 횟수가 다른 변수와 함께 작용한다(상호작용)는 뜻이고, SHAP은 이 차이를 모든 순서에 걸쳐 평균해 하나의 숫자로 만든다.

**결과: TreeExplainer와 같다.** 64개 묶음 × 200그루를 직접 돈 값과 `shap.TreeExplainer`의 값이 변수 6개 모두에서 일치했다. 최대 차이는 고객 #861 **1.7e-15**, 고객 #6163 **1.4e-15**다(컴퓨터의 반올림 오차 수준). 직접 계산은 고객 한 명에 1.2\~1.4초, TreeExplainer는 0.005초다([SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)).

처음에는 고객 #6163에서 8.1e-5 차이가 났다. sklearn 나무는 입력을 **float32**로 바꾼 뒤 분기 기준과 비교하는데, 부채 비율 0.22는 float32로 정확히 표현되지 않아 기준 근처의 분기 3곳에서 다른 가지로 갔기 때문이다. 직접 계산도 float32로 비교하도록 맞추자 차이가 사라졌다.

#### SHAP 바로 앞의 방법: LIME (Ribeiro 외 2016)과 Kernel SHAP

SHAP 논문이 하나로 묶은 6가지 방법 가운데 하나가 LIME이다. 이 과제에서 LIME을 실행하지는 않았지만(명세 밖 라이브러리), SHAP이 무엇을 고쳤는지 보려면 LIME이 어떻게 일하는지 먼저 알아야 한다. 고객 한 명을 설명할 때 LIME은 다음 순서로 계산한다.

1. 그 고객 주변에 값을 이리저리 바꾼 **가짜 고객**을 많이 만든다.
2. 가짜 고객마다 원래 모델(여기서는 숲)의 예측 확률을 받는다.
3. 원래 고객과 **가까운** 가짜 고객일수록 무게를 크게 준다.
4. 그 무게로 직선(선형 모델)을 맞춘다. 직선의 기울기 하나하나가 그 변수의 몫이다.

숲 전체는 구불구불해서 직선 하나로 흉내 낼 수 없지만, 고객 한 명 **바로 근처**만 보면 직선으로도 꽤 비슷하다는 생각이다. 문제는 3단계의 "얼마나 가까우면 무게를 얼마나 줄까"를 사람이 정한다는 점이다.

**M. T. Ribeiro, S. Singh, C. Guestrin, "'Why Should I Trust You?': Explaining the Predictions of Any Classifier," KDD 2016.** ([arXiv](https://arxiv.org/abs/1602.04938))

> "The overall goal of LIME is to identify an interpretable model over the interpretable representation that is locally faithful to the classifier." (Section 3, p. 3)

"locally faithful"은 **이 고객 근처에서만** 원래 모델과 비슷하면 된다는 뜻이다. 숲 전체를 읽을 수 없으니 고객 한 명 주변만 직선으로 흉내 낸다.

**S. M. Lundberg, S.-I. Lee, NeurIPS 2017 (SHAP).** ([arXiv](https://arxiv.org/abs/1705.07874))

> "The LIME choices for these parameters are made heuristically; using these choices, Equation 2 does not recover the Shapley values." (Section 4.1, p. 5)

LIME은 "근처"의 가중치를 경험으로 정했고, 그래서 덧셈 검산(local accuracy) 같은 성질이 깨질 수 있다. SHAP은 같은 회귀 틀에서 가중치를 Shapley 값이 나오도록 정해 이 문제를 풀었다(Kernel SHAP). 이 과제의 Kernel SHAP이 interventional Tree SHAP과 최대 0.0015 차이로 거의 같았던 것이 이 연결이다([로그](logs/framework_compare.log) [2]).

이 과제의 고객 #861로 말하면, SHAP의 덧셈 검산(0.500 + 0.149 = 0.649)은 위 [SHAP 원 논문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)의 세 성질에서 나오는 것이고, LIME은 이 검산이 맞는다는 보장이 없다. Kernel SHAP과 Tree SHAP을 실제로 돌려 시간과 값을 비교한 결과는 [SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)에 있다.

### 모델 설명(XAI) 계보: 이 과제의 방법은 어디쯤인가

![모델 설명(XAI) 계보](figures/xai_lineage.png)

그림은 [`src/xai_lineage.py`](src/xai_lineage.py)가 그린다. 주황색 상자가 이 과제에서 실제로 계산한 방법(MDI, Permutation, Kernel SHAP, Tree SHAP)이다. 상자는 연도 비율이 아니라 시기별 칸에 놓았다(2001년과 2017년에 방법이 몰려 있어서). 연도는 원문이나 SHAP 2017의 참고문헌 목록에서 확인한 것만 적었고, 선형 계수는 시작 연도를 하나로 정할 수 없어 연도를 적지 않았다.

#### 갈래마다 무엇이 바뀌었나

| 갈래 | 질문 | 대표 방법 | 무엇이 바뀌었나 | 이 과제에서 |
|---|---|---|---|---|
| 본래 해석 가능한 모델 | 모델 자체를 읽을 수 있게 만들면? | 선형·로지스틱 회귀 계수, CART 결정 나무(1984) | 계수 하나 = 변수 하나의 무게. 읽기 쉽지만 복잡한 규칙은 못 배운다 | 쓰지 않음. 나무 200그루의 숲은 사람이 읽을 수 없다 |
| 모델 전체의 변수 중요도 | 모델 **전체**에서 어떤 변수가 중요한가? | MDI, Permutation(Breiman 2001), 부분 의존(Friedman 2001), MDI 편향 지적(Strobl 2007) | 학습 때 기록(MDI) → 섞어서 성능을 다시 재기(Permutation). 값의 종류가 많은 변수를 부풀리는 MDI의 문제를 Permutation이 줄였다 | MDI 5.0%, Permutation 0.2%를 노이즈 3변수에 줌 ([트리 기본 중요도와 SHAP 비교](#트리-기본-중요도와-shap-비교)) |
| 국소 근사 (모델 무관) | 고객 **한 명** 주변에서 모델을 단순하게 흉내 내면? | LIME(2016) | 어떤 모델이든 "이 고객 근처"만 선형 모델로 맞춘다. 고객 한 명 단위 설명이 처음 쉬워졌다. 다만 근처의 범위·가중치를 사람이 정한다 | 실행 안 함 (명세 밖 라이브러리) |
| 협력 게임 (Shapley) | 예측을 변수들에게 **공정하게 나누면**? | Shapley 값(1953) → Shapley regression(2001) → Shapley sampling(2014) → SHAP·Kernel SHAP(2017) → Tree SHAP(2020) | 몫을 나누는 "공정함"을 세 성질로 정하면 답이 하나뿐(Shapley 값)이다. SHAP은 LIME 등 6가지 방법을 이 하나로 묶었고, Tree SHAP은 나무 모델에서 지수 시간 계산을 다항 시간으로 줄였다 | **분석 전체가 Tree SHAP**. Kernel SHAP과 interventional은 비교용 |
| 기울기 기반 (신경망) | 신경망에서 입력을 조금 바꾸면 출력이 얼마나 변하나? | LRP(2015), DeepLIFT(2017), Integrated Gradients(2017) | 신경망의 기울기를 따라 몫을 나눈다. 빠르지만 신경망 전용 | 해당 없음 (나무 모델) |
| 반사실·행동 제안 | 무엇을 **바꾸면** 결과가 바뀌나? | 반사실 설명(Wachter 2017), Actionable Recourse(Ustun 2019) | "왜?"에서 "어떻게 하면?"으로. 바꿀 수 있는 변수(소득, 부채)만 써서 승인까지의 최소 변화를 찾는다 | 직접 계산 안 함. 대시보드에서 값을 바꿔 보는 것이 가장 가깝다 |
| 기준 분포·인과 | 변수를 "모른다"를 무엇으로 채우나? | Janzing 2019, Chen 2020, 인과 Shapley(Heskes 2020) | 같은 SHAP이라도 빈칸을 채우는 방식에 따라 값이 달라진다는 것을 정리했다 | path와 interventional에서 연소득 SHAP 부호가 반대 ([SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)) |

**한 줄 요약**: "모델 전체의 중요도 순위"(MDI, Permutation) → "고객 한 명의 설명"(LIME) → "고객 한 명의 설명을 공정하게, 더하면 예측이 되도록"(SHAP) → "무엇을 바꾸면 되나"(반사실)로 질문이 바뀌어 왔다. 이 과제는 셋째 단계(Tree SHAP)에 있고, 둘째 단계 이전의 방법(MDI, Permutation)과 나란히 비교했다.

**원문 발췌는 방법을 쓰는 자리에 있다.** 위 갈래의 논문은 이 문서에서 그 방법을 계산하거나 해석하는 곳에 붙였다.

| 갈래 | 논문 | 붙인 곳 |
|---|---|---|
| 모델 전체의 변수 중요도 | Breiman 2001 §10, Strobl 외 2007 | [트리 기본 중요도와 SHAP 비교](#원-논문에서-breiman-2001-10절-strobl-외-2007) |
| 모델 전체의 변수 중요도 | Friedman 2001 §8.2 (부분 의존) | [Dependence Plot 인사이트](#원-논문에서-friedman-2001-부분-의존-그림) |
| 국소 근사 | Ribeiro 외 2016 (LIME) | [바로 위](#shap-바로-앞의-방법-lime-ribeiro-외-2016과-kernel-shap) |
| 협력 게임 | Lundberg & Lee 2017, Lundberg 외 2020 | [SHAP 원 논문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020) |
| 협력 게임 (설명 시험) | Ribeiro 외 2016 Figure 6, 7 | [Global SHAP 해석](#원-논문과-같은-시험-설명이-진짜-중요한-변수를-찾았나) |
| 기준 분포·인과 | Chen 외 2020, Janzing 외 2019 | [SHAP 계산 방법과 중요도 방법](#원-논문에서-chen-외-2020-janzing-외-2019) |
| 반사실·행동 제안 | Wachter 외 2017, Ustun 외 2019 | [실행 제언](#원-논문에서-wachter-외-2017-ustun-외-2019) |
| 후속 방법 | Heskes 외 2020, Fisher 외 2019 | [이 과제의 한계를 푸는 후속 방법](#이-과제의-한계를-푸는-후속-방법) |

#### 이 과제의 결과와 계보의 연결

| 이 과제에서 본 것 (숫자) | 계보에서의 위치 | 의미 |
|---|---|---|
| MDI가 노이즈 3변수에 5.0%, Permutation은 0.2% | Breiman 2001 §10, Strobl 2007 | 학습 기록을 더하는 방법(MDI)에서 다시 재 보는 방법(Permutation)으로 넘어간 이유가 이 과제에서도 그대로 나왔다 |
| Kernel SHAP 고객 1명 0.129초, Tree SHAP(path) 0.006초 | Lundberg & Lee 2017 → Lundberg 외 2020 | 모델을 가리지 않는 근사(Kernel)에서 나무 전용 정확 계산(Tree)으로 오며 약 20배 빨라졌다. 변수가 6개뿐이라 Kernel도 거의 정확했다 |
| path와 interventional에서 연소득 SHAP −0.085 vs +0.047 | Chen 2020, Janzing 2019 | SHAP 다음 세대의 핵심 논쟁("빈칸을 무엇으로 채우나")이 이 과제에서도 부호를 바꿀 만큼 컸다 |
| Dependence Plot의 연체 0 → 1회 계단 (부분 의존 +21.4%p, SHAP 평균 +24.9%p) | Friedman 2001의 부분 의존 → SHAP Dependence | 평균 곡선 대신 고객마다 점을 찍어 같은 값에서의 흩어짐(상호작용)까지 보였다 |
| 대시보드에서 연체 0 → 2회로 바꾸면 1.5% → 63.1% | Wachter 2017, Ustun 2019 | "왜?"(SHAP) 다음 질문인 "무엇을 바꾸면?"을 손으로 확인한 셈이다. 자동으로 최소 변화를 찾지는 않는다 |

### DBSCAN과 Hierarchical: 다른 방식으로 묶는다

![DBSCAN과 Hierarchical](figures/arch_dbscan_hierarchical.png)

- **DBSCAN (왼쪽, 고객 120명 × 연소득·부채 비율 2개)**: 반지름 0.35 원 안에 자기 자신을 포함해 4명 이상이 있으면 "핵심"(75명), 핵심의 원 안에는 있지만 스스로는 핵심이 아니면 "경계"(16명), 어디에도 안 들면 "노이즈"(29명)다. 핵심끼리 원이 겹치면 한 군집으로 이어 붙여 5개 군집이 생겼다. K를 미리 정하지 않는다.
- **Hierarchical Ward (오른쪽, 고객 12명 × 입력 6개)**: 처음엔 12명이 각자 무리다. 합쳤을 때 무리 안 퍼짐이 가장 적게 늘어나는 두 무리를 하나씩 합친다. 첫 번째 합침의 높이 1.43, 마지막(11번째) 6.17. 빨간 선에서 자르면 4무리가 된다. 전체 데이터 결과는 [보너스 2](#보너스-2-군집화-알고리즘-비교)에 있다.

#### 원 논문에서: Ester 외 (1996), DBSCAN

> "The key idea is that for each point of a cluster the neighborhood of a given radius has to contain at least a minimum number of points, i.e. the density in the neighborhood has to exceed some threshold." (Section 3, p. 227)

군집 안의 점 주변(반지름 Eps)에는 점이 일정 수(MinPts) 이상 있어야 한다. 즉 군집은 **빽빽한 곳**이다. 논문의 정의를 옮기면 다음과 같다(스캔본의 기호가 깨져 표준 표기로 옮겼다).

| 정의 | 내용 | 이 과제 예시 (위 왼쪽 그림) |
|---|---|---|
| Definition 1 (Eps-neighborhood, p. 227) | N_Eps(p) = {q ∈ D ∣ dist(p, q) ≤ Eps} | 반지름 0.35 원 |
| Definition 2 (directly density-reachable, p. 228) | p ∈ N_Eps(q)이고 \|N_Eps(q)\| ≥ MinPts ("core point condition") | `min_samples=4` |
| Definition 5 (cluster, p. 228) | 밀도로 이어지는 점을 모두 포함하고(Maximality), 안의 점끼리는 모두 밀도로 연결된다(Connectivity) | 군집 5개 |
| Definition 6 (noise, p. 228) | 어느 군집에도 속하지 않는 점 | 노이즈 29명 |

N_Eps(q)에는 q 자신도 들어간다(자기와의 거리 0 ≤ Eps). sklearn의 `min_samples`도 같아서 문서에 "This includes the point itself"라고 적혀 있다. 그래서 위 그림의 "핵심"은 **자기 자신을 포함해** 원 안에 4명 이상인 고객이다.

> "Therefore, we eliminate the parameter MinPts by setting it to 4 for all databases (for 2-dimensional data)." (Section 4.2, p. 230)

2차원 데이터에는 MinPts = 4로 충분하다고 했다. 위 2차원 예시의 `min_samples=4`가 이 값이다. Eps는 점마다 k번째로 가까운 이웃까지의 거리(k-dist)를 정렬한 그래프(sorted k-dist graph)에서 고르고, 노이즈 비율을 짐작할 수 있으면 그 비율로 경계를 정하자고 제안했다. [보너스 2](#보너스-2-군집화-알고리즘-비교)에서 6차원 데이터에 `min_samples=12`(2 × 변수 6개)를 쓰고 k-거리의 90% 지점을 eps로 고른 것(노이즈를 약 10%로 본 것)이 이 방법을 따른 것이다.

세는 방법은 한 가지 다르다. 논문의 k-dist는 **자기 자신을 빼고** 센 k번째 이웃까지의 거리다(논문도 그 반지름 안에는 "exactly k+1 points"가 있다고 적었다). 이 과제의 k-거리는 sklearn `kneighbors`가 자기 자신을 첫 이웃(거리 0)으로 돌려주므로 **자기 자신을 포함해** 센 12번째 점까지의 거리, 즉 자기 말고 11번째 이웃까지의 거리다. `min_samples`도 자기를 포함해 세므로, 이렇게 세면 "k-거리 ≤ eps"와 "핵심 점"이 정확히 같은 조건이 된다.

#### 원 논문에서: Ward (1963), "Hierarchical Grouping to Optimize an Objective Function"

Ward는 무리를 합칠 때마다 잃는 정보를 목적 함수로 두고, 그 손실이 **가장 작은 두 무리를 합치는** 방법을 제안했다. 목적 함수로 무리 안 오차 제곱합(퍼짐)을 쓴 것이 오늘날 "Ward 연결"(`linkage="ward"`)이다. 이 논문은 공개된 원문을 구하지 못해 문장을 직접 인용하지 않았다.

### 군집의 계보 (짧게)

위 [모델 설명(XAI) 계보](#모델-설명xai-계보-이-과제의-방법은-어디쯤인가)와 같은 방식으로 정리하면, 이 과제의 K-Means가 가장 오래된 갈래에 있다. 보너스 2에서 비교한 Ward와 DBSCAN은 그다음 갈래다.

| 시기 | 방법 | 무엇이 바뀌었나 | 이 과제 | 원문 확인 |
|---|---|---|---|---|
| 1957 (출판 1982) | Lloyd 알고리즘 (k-means) | 중심과 배정을 번갈아 맞춘다 | **분석에 씀** (K=4) | 확인 |
| 1963 | Ward 계층 군집 | 합칠 때 늘어나는 퍼짐이 가장 작은 둘을 합친다. K를 나중에 정한다 | 보너스 2 (ARI 0.38) | 못 함 |
| 1996 | DBSCAN (밀도 기반) | 빽빽한 곳만 군집, 나머지는 노이즈. 모양이 둥글지 않아도 된다 | 보너스 2 (군집 1개) | 확인 |
| 2001 | 스펙트럴 군집 (Ng, Jordan, Weiss) | 점들의 이웃 관계를 행렬로 만들고 그 고유벡터 공간에서 k-means | 안 씀 | 확인 |
| 2003, 2007 | Elkan 가속, k-means++ | 같은 k-means를 더 빠르게, 더 좋은 시작점에서 | 비교에 씀 | 확인 |
| 2016 | DEC (딥 임베딩 군집, Xie 외) | 신경망으로 "군집이 잘 되는 좌표"를 배우면서 동시에 군집 | 안 씀 | 확인 |

스펙트럴 군집 논문은 k-means의 약점을 이렇게 짚었다.

> "K-means easily fails when clusters do not correspond to convex regions" (Ng, Jordan, Weiss 2001, Section 4, p. 6)

볼록한(둥글게 뭉친) 모양이 아닌 군집, 예를 들어 초승달이나 고리 모양은 중심 하나로 대표할 수 없다는 뜻이다. DEC 논문(ICML 2016) Table 2(p. 5)에는 같은 데이터에서 군집 정확도를 비교한 숫자가 있다.

| 방법 | MNIST (손글씨 숫자) | REUTERS-10k (뉴스 기사) |
|---|---|---|
| k-means | 53.49% | 52.42% |
| DEC w/o backprop (좌표를 고정) | 79.82% | 70.05% |
| DEC | **84.30%** | **72.17%** |

이미지·글처럼 원래 좌표(픽셀, 단어 빈도)가 군집에 맞지 않는 데이터에서는 좌표를 배우는 것이 크게 도왔다. 이 과제의 입력 6개는 서로 상관이 거의 없고(최대 0.031) 뚜렷한 덩어리가 없다(Silhouette 0.13). 이런 데이터에서는 좌표를 새로 배워도 **없는 덩어리를 만들 수는 없으므로**, 더 복잡한 군집법보다 K-Means로 구역을 나누고 해석에 집중한 선택이 맞다고 본다(DEC를 이 데이터에 직접 돌려 보지는 않았다).

## 인사이트 리포트

명세의 README 권장 구조(문제/목표, 군집 요약, 페르소나 정의, Global SHAP, Local 사례 2건, 실행 제언, 한계/추가 실험)를 따랐다. 숫자는 모두 [`logs/`](logs/)에서 왔다.

### 문제와 목표

은행이 대출 심사에 AI를 쓰면, 금융 당국과 고객은 "왜 거절했는가"를 묻는다. 정확도만 높은 블랙박스로는 답할 수 없다. 이 분석의 목표는 (1) 고객을 비슷한 무리(페르소나)로 나눠 영업팀이 "누구에게 무엇을 할지" 정하게 하고, (2) 연체 위험을 예측하는 모델을 만든 뒤, (3) SHAP으로 모델 전체의 판단 기준과 고객 한 명의 거절·승인 사유를 숫자와 그림으로 설명하는 것이다.

### 데이터 준비

- **데이터**: 명세 코드([`src/data_gen.py`](src/data_gen.py))로 만든 10,000명. 결측치 0개, 연체(`is_overdue=1`) 1,201명(12.01%).
- **이상치**: IQR 규칙에 걸리는 값이 연소득 40개, 연체 횟수 150개(3\~4회) 있었지만 **지우지 않았다**. 생성 규칙에서 나온 진짜 값이고, 특히 연체가 많은 고객은 리스크 분석의 핵심이라 지우면 고위험군 자체가 사라진다.
- **스케일링**: 스케일링 전 표준편차가 연소득 1,934, 부채 비율 0.29로 6,700배 차이가 난다. 그대로 거리를 재면 소득만으로 군집이 갈린다. StandardScaler로 모든 변수를 평균 0, 표준편차 1로 맞췄다.
- **임의 컬럼 추가·외부 데이터·증강 없음**. "소득 대비 소비" 같은 파생 변수도 만들지 않았다.

### 최적 K 선정

![K 선정](figures/cluster_k_selection.png)

| K | Inertia | 감소율 | Silhouette | seed 0\~4 범위 |
|---|---|---|---|---|
| 2 | 52,274 | | **0.1375** | 0.1275 \~ 0.1375 |
| 3 | 47,232 | 9.6% | 0.1244 | 0.1202 \~ 0.1232 |
| **4** | **43,140** | **8.7%** | **0.1289** | 0.1267 \~ 0.1291 |
| 5 | 39,831 | 7.7% | 0.1317 | 0.1308 \~ 0.1328 |
| 6 | 37,296 | 6.4% | 0.1330 | 0.1321 \~ 0.1330 |
| 10 | 30,669 | 4.4% | **0.1379** | 0.1378 \~ 0.1386 |

(K = 7\~9는 [로그](logs/analysis_clustering.log)의 [2] 참고)

명세 가이드의 세 기준을 순서대로 적용했다.

1. **Silhouette (우선)**: 가장 높은 값은 K=10(0.1379), 그다음 K=2(0.1375)다. 하지만 K=2\~10 전체가 0.124\~0.138 안에 있고, K=4와 최댓값의 차이는 0.009로 seed만 바꿔도 생기는 흔들림(K=2: 0.1275\~0.1375, 폭 0.01)과 비슷하다. 모두 0.25 미만이라 "뚜렷한 덩어리가 없다" 수준이다. → **K를 정해 주지 못한다.**
2. **Elbow (보조)**: Inertia 감소율이 9.6% → 8.7% → 7.7% → 6.4% → …로 서서히 줄어 팔꿈치가 없다. → **역시 K를 정해 주지 못한다.**
3. **해석 가능성 (최종)**: 그래서 K=2\~5의 군집 모양을 비교했다([로그](logs/analysis_clustering.log)의 [5]).
   - **K=2**: "연체 0회(6,069명) vs 1회 이상(3,931명)"으로만 나뉜다. 부채나 소득 차이가 없어 마케팅 전략을 나눌 수 없다.
   - **K=3**: 연체 이력 그룹, 고부채 그룹, 저부채 그룹. 고위험군에 연체 1회 고객이 섞여 실제 연체율이 22.5%로 흐려진다.
   - **K=4**: 연체 2회 이상(실제 연체율 38.9%), 저부채(2.9%), 고부채 장년(13.8%), 고부채 청년(11.9%)으로 **위험도가 뚜렷이 갈리고**, 각 무리를 한 문장으로 부를 수 있다.
   - **K=5**: K=4의 고위험군은 그대로이고, 나머지가 신용카드 수(2.8개 vs 7.1개)로 더 쪼개진다. 카드 수는 연체와 상관없는 변수라 페르소나만 늘고 전략은 늘지 않는다.

   → **K=4**로 정했다. K=10은 군집 하나가 평균 1,000명으로, 영업팀이 10개 전략을 따로 운영하기 어렵다.

### 군집 요약

| 군집 | 페르소나 | 고객 수 (비율) | 나이 | 연소득(만원) | 소비 점수 | 부채 비율 | 카드 수 | 6개월 연체 | 신용 점수* | 실제 연체율* |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | **연체 반복 고위험군** | 963 (9.6%) | 44.9 | 5,030 | 50.8 | 0.49 | 4.9 | **2.17** (전원 2\~4회) | **293** | **38.9%** |
| 0 | **고부채 5060 장년층** | 2,749 (27.5%) | **58.1** | 4,805 | 48.8 | **0.68** | 4.9 | 0.34 (0\~1회) | 358 | 13.8% |
| 1 | **고부채 2030 청년층** | 2,918 (29.2%) | **31.3** | 5,213 | 45.4 | **0.68** | 5.0 | 0.34 (0\~1회) | 371 | 11.9% |
| 2 | **저부채 안정층** | 3,370 (33.7%) | 45.1 | 5,066 | 54.3 | **0.20** | 5.1 | 0.31 (0\~1회) | **416** | **2.9%** |
| | 전체 평균 | 10,000 | 44.6 | 5,034 | 49.9 | 0.50 | 5.0 | 0.51 | 375 | 12.0% |

\* 신용 점수와 실제 연체율은 군집을 만들 때 **쓰지 않았다**. 군집을 만든 뒤 "이 무리는 실제로 얼마나 위험했나"를 확인하려고 붙였다.

![군집별 평균 히트맵](figures/cluster_profile_heatmap.png)

**그림 읽기 (비즈니스 해석)**: 색은 전체 평균보다 얼마나 높은지(빨강)·낮은지(파랑)를 표준편차 단위로 보여 준다. 군집을 가른 변수는 **연체 횟수, 부채 비율, 나이** 세 가지였다. 연체 횟수는 군집 3을 완전히 갈랐다(연체 2회 이상 963명 = 군집 3 전원). 군집을 만들 때 타겟을 넣지 않았는데도 실제 연체율이 2.9%부터 38.9%까지 13배 차이가 났다. "고객 정보만으로 나눈 무리가 리스크 등급 역할을 한다"는 뜻이다.

![PCA 산점도](figures/cluster_pca_scatter.png)

**PCA 그림 읽기**: 6차원 고객 정보를 2차원으로 줄여 찍었다. 두 축이 전체 정보의 **34.6%**만 담는다(PC1 17.5%, PC2 17.1%, [설명된 분산 그림](figures/pca_explained_variance.png)). 그래서 군집이 겹쳐 보인다. 특히 고위험군(노랑)은 평면 가운데에 흩어져 있는데, 이 무리를 가른 연체 횟수가 PC1에 0.23, PC2에 0.00만 들어가기 때문이다([loading 그림](figures/pca_loadings.png)). **PC1, PC2는 원래 변수가 아니다.** PC1은 "소비 점수(+0.63)와 나이(+0.43)가 높고 부채(−0.56)가 낮은 방향"을 섞은 축이라, "PC1이 크면 우량"처럼 해석하면 안 된다. 페르소나는 위 표의 원래 변수로 설명한다.

### 페르소나 정의

명세 예시처럼 군집마다 수치 특징, 행동 해석, 추천 액션을 3줄로 적었다.

- **군집 3: 연체 반복 고위험군** (9.6%)
  - 수치: 최근 6개월 연체 2\~4회(평균 2.17회), 소득·부채는 평균 수준. 신용 점수 293점(전체 375점), 실제 연체율 38.9%.
  - 해석: 돈을 못 버는 사람이 아니라 **갚는 습관이 무너진** 고객이다. 소득과 부채가 평균이라 연체 이력 말고는 다른 고객과 구별되지 않는다.
  - 액션: → 신규 대출·한도 상향 보류, 연체 상환 프로그램과 자동이체 등록 안내, 6개월 무연체 시 재심사.
- **군집 0: 고부채 5060 장년층** (27.5%)
  - 수치: 평균 58세, 부채 비율 0.68(전체 0.50), 연소득 4,805만원(네 군집 중 최저), 연체 0\~1회. 실제 연체율 13.8%.
  - 해석: 연체 이력은 깨끗한 편이지만 **빚이 많고 소득이 조금 낮아** 여유가 적다. 은퇴가 다가오면 소득이 줄어 부담이 커질 수 있다.
  - 액션: → 고금리 부채를 묶는 대환대출, 부채 감축 상담. 신규 대출은 부채 비율 확인 후 보수적으로.
- **군집 1: 고부채 2030 청년층** (29.2%)
  - 수치: 평균 31세, 부채 비율 0.68, 연소득 5,213만원(네 군집 중 최고), 연체 0\~1회. 실제 연체율 11.9%.
  - 해석: 부채 비율은 장년층과 같지만 **소득이 받쳐 줘서** 위험이 조금 낮다. 소득이 앞으로 오를 가능성이 큰 성장 고객이다.
  - 액션: → 부채 관리 알림과 소액·단기 상품, 연체 1회 발생 시 조기 경보. 소득 증빙이 늘면 한도를 단계적으로 올린다.
- **군집 2: 저부채 안정층** (33.7%)
  - 수치: 부채 비율 0.20(전체 평균의 40%), 연체 0\~1회, 소비 점수 54.3(네 군집 중 최고). 신용 점수 416점, 실제 연체율 2.9%.
  - 해석: 빚이 적고 소비가 활발한 **가장 안전한 핵심 고객**이다.
  - 액션: → 프리미엄 카드, 대출 한도 상향 제안, 장기 거래 우대.

**나이로 나뉜 두 군집에 대한 주의**: 군집 0과 1을 가른 것은 나이인데, 아래 SHAP 분석에서 나이는 연체 예측에 거의 영향이 없었다(평균 |SHAP| 비중 1.0%). K-Means는 위험과 상관없이 "표준화된 공간에서 넓게 퍼진 변수"를 따라 나누기 때문이다. 그래서 두 군집의 리스크 전략은 비슷하게 가고, 나이 차이는 **상품과 채널(마케팅)** 차이로만 쓴다.

### 분류 모델

명세는 "Mission 23(A5-1)에서 학습한 분류 모델"을 해석하라고 한다. 이 저장소는 저장소 하나만으로 처음부터 끝까지 재현되도록, **같은 데이터와 같은 방식으로 모델을 이 저장소 안에서 다시 학습했다**([명세에서 확인할 점](#명세에서-확인할-점)).

| 항목 | 설정 | 이유 |
|---|---|---|
| 모델 | `RandomForestClassifier(n_estimators=200, class_weight="balanced")` | 명세가 Tree 기반 모델(Random Forest 등)을 요구. TreeExplainer로 정확한 SHAP 계산 가능 |
| 입력 | 입력 변수 6개 (`credit_score` 제외) | `is_overdue`가 `credit_score`로 만들어져 넣으면 순환 설명이 된다 ([한계와 추가 실험](#한계와-추가-실험)) |
| 분할 | 학습 8,000 / 테스트 2,000, 층화 (연체율 12.01% / 12.00%) | 연체 비율을 양쪽에 똑같이 |
| 불균형 처리 | `class_weight="balanced"` | 연체 1명에 정상 약 7.3명 몫의 무게. 연체자를 놓치지 않게 |
| 튜닝 | GridSearchCV: `max_depth` {4, 6, 8, None} × `min_samples_leaf` {1, 10, 30}, 5겹, 기준 AUC | 최적 `max_depth=8, min_samples_leaf=10`, CV AUC 0.9478 |

| 테스트 지표 | 값 | 뜻 |
|---|---|---|
| AUC | **0.9422** | 연체자와 정상 고객을 한 명씩 뽑으면 94%의 확률로 연체자에게 더 높은 위험을 준다 |
| Recall | 0.8625 | 실제 연체자 240명 중 207명을 거절로 잡았다 |
| Precision | 0.4726 | 거절한 438명 중 실제 연체자는 207명 |
| F1 | 0.6106 | |
| 혼동 행렬 (임계값 0.5) | TN 1,529 · FP 231 · FN 33 · TP 207 | 2,000명 중 438명(21.9%) 거절 |

### Global SHAP 해석

SHAP 값은 "이 변수가 이 고객의 연체 확률을 몇 %p 올렸나(+)/내렸나(−)"이다. 테스트 고객 2,000명 전부에 TreeExplainer를 적용했다(명세 권장 1,000\~2,000건). **기준값 + SHAP 합 = 예측 확률**이 2,000명 모두에서 오차 5.0e-15 이하로 맞았다([로그](logs/analysis_shap.log)의 [3]).

![SHAP Summary Plot](figures/shap_summary.png)

| 순위 | 변수 | 평균 \|SHAP\| | 비중 | 방향 (값과 SHAP의 상관) | 해석 |
|---|---|---|---|---|---|
| 1 | **연소득** | 0.238 | **45.2%** | −0.91 (클수록 위험 ↓) | 가장 큰 판단 기준. 소득이 낮은 고객(파랑)은 오른쪽(위험 ↑)으로 최대 +0.41, 높은 고객(빨강)은 왼쪽으로 최대 −0.56 |
| 2 | **6개월 연체 횟수** | 0.155 | **29.5%** | +0.93 (많을수록 위험 ↑) | 연체 0회(파랑)는 한 덩어리로 −0.10\~−0.30, 1회 이상(보라·빨강)은 거의 모두 0 이상(792명 중 1명만 −0.001). 0회냐 아니냐가 가장 선명하게 갈린다 |
| 3 | **부채 비율** | 0.117 | **22.1%** | +0.92 (높을수록 위험 ↑) | 소득보다 폭이 좁다(−0.31\~+0.23). 위험을 더하고 빼는 보조 기준 |
| 4\~6 | 소비 점수, 나이, 신용카드 수 | 0.008, 0.005, 0.004 | 합 3.2% | | 0 근처에 몰려 있다. 판정에 거의 안 쓰였다 |

([변수 중요도 막대 그림](figures/shap_importance_bar.png))

**모델이 "진짜 규칙"을 배웠는지 확인**: 이 데이터는 생성 규칙을 알 수 있다. 신용 점수 = 300 + 0.03 × 소득 − 50 × 연체 횟수 − 100 × 부채 비율 + 잡음이고, 연체는 신용 점수 하위 15%에서 생긴다. 세 변수가 신용 점수를 흔드는 크기(계수 × 표준편차)는 소득 0.03 × 1,934 ≈ 58점, 연체 50 × 0.72 ≈ 36점, 부채 100 × 0.29 ≈ 29점으로 비율이 **47 : 29 : 24**다. SHAP 상위 3개의 비율(45.2 : 29.5 : 22.1을 세 개끼리 다시 나누면 **47 : 30 : 23**)과 거의 같다. 나이·소비 점수·카드 수는 생성 규칙에 아예 없고, SHAP도 0에 가깝다. 모델이 데이터의 실제 구조를 따라 판단하고 있다는 근거다.

**비즈니스 해석**: 심사에서 가장 무게가 큰 것은 **갚을 능력(소득)**이고, 그다음이 **갚아 온 기록(연체)**, 그다음이 **이미 진 빚(부채)**이다. 나이, 소비 성향, 카드 개수로 고객을 차별해서는 안 되며, 이 모델도 실제로 그렇게 하지 않는다는 것을 숫자로 보여 줄 수 있다.

#### 원 논문과 같은 시험: 설명이 "진짜 중요한 변수"를 찾았나

설명 방법에는 이미지 분류의 정확도 같은 공인 점수판이 없다. 정답이 "모델이 실제로 쓴 변수"인데, 보통은 그것을 모르기 때문이다. 그래서 원 논문들은 **정답을 아는 모델**을 일부러 만들어 시험한다. LIME 논문이 쓴 방법과 이 과제가 쓴 방법이 같다.

| 시험 | 정답을 아는 이유 | 결과 | 출처 |
|---|---|---|---|
| LIME 논문: 책 리뷰 데이터, 변수를 10개 이하만 쓰는 로지스틱 회귀 | 모델이 쓴 변수를 안다 | 중요 변수를 찾은 비율(recall): 무작위 17.4%, parzen 72.8%, greedy 64.3%, **LIME 92.1%** | Ribeiro 외 2016, Figure 6(a), p. 6 |
| 같은 데이터, 결정 나무 | 같음 | 무작위 20.6%, parzen 78.9%, greedy 37.0%, **LIME 97.0%** | Figure 6(b) |
| DVD 리뷰 데이터, 로지스틱 회귀 / 결정 나무 | 같음 | LIME 90.2% / 97.8% (greedy 63.4% / 47.6%) | Figure 7 |
| **이 과제**: 생성 규칙을 아는 합성 데이터 | 신용 점수 = 소득·연체·부채만으로 만듦 | 규칙 비율 47 : 29 : 24, SHAP 상위 3개 비율 47 : 30 : 23. 규칙에 없는 3변수 몫: MDI 5.0%, SHAP 3.2%, Permutation 0.2% | [Global SHAP 해석](#global-shap-해석), [로그](logs/analysis_shap.log) [3], [9] |

LIME 표에서 greedy(변수를 하나씩 빼 보는 방법)가 결정 나무에서 37.0%로 떨어진 이유를 원 논문은 "변수 하나만 바꾸면 예측이 안 변하는 경우가 많아서"라고 적었다. 나무 모델은 여러 변수가 함께 갈림길을 정하기 때문이다. 이 과제의 [직접 계산](#직접-계산해-보기-shap-값-하나는-어떻게-나오나)에서 연체 횟수의 몫이 다른 변수를 모를 때 +0.253, 다 알 때 +0.435로 달랐던 것이 같은 현상이다. SHAP은 하나씩 빼는 대신 모든 순서(720가지)를 평균해서 이 문제를 피한다.

### 트리 기본 중요도와 SHAP 비교

"변수 중요도"는 계산하는 방법이 여러 가지다. 같은 모델에 세 가지를 모두 계산해 비중(%)으로 나란히 놓았다([로그](logs/analysis_shap.log)의 [9]).

![중요도 세 가지 비교](figures/importance_compare.png)

| 변수 | 트리 기본 중요도 (MDI) | Permutation (AUC 하락) | 평균 \|SHAP\| |
|---|---|---|---|
| 연소득 | 52.7% | 55.0% (AUC −0.223) | 45.2% |
| 6개월 연체 횟수 | 26.1% | 28.1% (−0.114) | 29.5% |
| 부채 비율 | 16.2% | 16.6% (−0.067) | 22.1% |
| 소비 점수 · 나이 · 신용카드 수 | 2.2 · 1.8 · 1.0 (합 **5.0%**) | 0.0 · 0.0 · 0.2 (합 **0.2%**) | 1.5 · 1.0 · 0.7 (합 **3.2%**) |

**세 방법은 무엇을 재나 (계산 원리)**

| | 트리 기본 중요도 (MDI, `feature_importances_`) | Permutation Importance | SHAP (평균 \|SHAP\|) |
|---|---|---|---|
| 질문 | 나무를 만들 때 이 변수로 나눠서 **불순도(지니)가 얼마나 줄었나** | 이 변수 값을 고객끼리 **뒤섞으면 성능(AUC)이 얼마나 떨어지나** | 이 변수가 **고객 한 명의 예측 확률을 몇 %p 움직였나** |
| 계산 재료 | 학습 데이터 (나무 200그루의 분기 기록을 합산) | 테스트 데이터 + 정답 (10번 섞어 평균) | 테스트 데이터 (정답 불필요) |
| 숫자 예시 | (예시) 한 마디에서 지니가 0.20 → 0.12로 줄면 0.08 × 그 마디에 있는 고객 비율만큼 점수를 받는다 | 소득을 섞자 AUC 0.942 → 0.719, 하락 0.223 | 고객 #861: 연체 횟수 +0.338, 부채 비율 −0.096, 소득 −0.085. 이런 값을 2,000명에 대해 절댓값 평균 |
| 방향(+/−) | 없음 | 없음 | **있음** (올렸나 내렸나) |
| 고객 한 명 설명 | 불가 | 불가 | **가능** (Waterfall, Force) |
| 단위 | 합이 1인 비율 | AUC 하락폭 | 연체 확률 (%p) |

**왜 결과가 다른가**
1. **MDI는 노이즈 변수도 점수를 받는다 (5.0%).** MDI는 학습할 때 나눈 기록을 그대로 더한다. 나이(50가지 값)나 소비 점수(99가지 값)처럼 값의 종류가 많은 변수는 나눌 자리가 많아서, 학습 데이터의 우연한 차이에도 분기가 생긴다. 생성 규칙에 없는 세 변수가 5.0%를 받은 이유다. 그 분기는 새 고객에게는 쓸모가 없어서, 테스트 데이터로 재는 Permutation은 0.2%만 준다.
2. **Permutation은 연소득을 더 크게 본다 (55.0%).** "없애면 얼마나 망가지나"를 재기 때문에, 대체할 수 없는 가장 큰 정보(소득)를 섞으면 순위 전체가 무너져 AUC가 크게 떨어진다. 반대로 소비 점수는 섞어도 AUC가 0.0009 *올라서*(우연) 0으로 잘랐다.
3. **SHAP은 부채 비율을 더 크게 본다 (22.1%).** SHAP은 성능이 아니라 **확률이 움직인 양**을 잰다. 부채 비율은 0\~1에 고르게 퍼져 있어 거의 모든 고객의 확률을 조금씩 움직인다. 순위(AUC)를 바꾸는 힘은 소득보다 작지만 확률을 미는 양은 크다. 데이터 생성 규칙의 비율(47 : 29 : 24)과는 SHAP이 가장 가깝다.

**언제 무엇을 쓰나 (용도)**

| 상황 | 추천 | 이유 |
|---|---|---|
| 모델을 만들며 빠르게 훑어보기 | MDI | 학습이 끝나면 공짜로 나온다. 단, 연속형·값 많은 변수를 부풀리므로 순위 확인용으로만 |
| 변수를 빼도 될지 결정 (변수 선택) | Permutation | "빼면 성능이 얼마나 떨어지나"에 직접 답한다. 이 데이터에서는 나이·소비 점수·카드 수를 빼도 된다는 근거 |
| 거절 사유 안내, 규제 설명, 고객 상담 | **SHAP** | 방향과 고객 한 명 단위의 설명이 되는 유일한 방법. 기준값 + SHAP 합 = 예측 확률로 검산된다 |
| 리스크 정책 보고 (전체 경향) | SHAP Summary + Permutation | 무엇이 확률을 움직이나(SHAP)와 무엇이 성능을 지탱하나(Permutation)를 함께 보여 준다 |

#### 원 논문에서: Breiman (2001) 10절, Strobl 외 (2007)

위 세 방법 가운데 둘(MDI, Permutation)은 SHAP(2017)보다 먼저 나왔다. MDI(학습 때 불순도가 줄어든 양을 더하기)는 결정 나무 CART(Breiman 외 1984)에서 왔는데, 이 원문은 구하지 못했고 Friedman 2001 §8.1이 출처로 인용하는 것만 확인했다. Permutation은 Random Forest 원 논문 10절에서 나왔다.

**L. Breiman, "Random Forests," 2001, Section 10 (Permutation Importance).** ([저자 공개본](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf))

> "A forest of trees is impenetrable as far as simple interpretations of its mechanism go." (Section 10, p. 18)
>
> "After each tree is constructed, the values of the mth variable in the out-of-bag examples are randomly permuted and the out-of-bag data is run down the corresponding tree." (Section 10, p. 18)

Random Forest를 만든 사람이 직접 "숲은 들여다볼 수 없다"고 적고, 그 해결책으로 **변수 하나를 섞어서 성능이 얼마나 떨어지는지** 재는 방법을 냈다. 원 논문은 나무마다 학습에 안 쓴 고객(out-of-bag)으로 오분류율 증가를 쟀고, 이 저장소는 sklearn `permutation_importance`로 테스트 고객 2,000명의 AUC 하락을 쟀다. 재료가 다를 뿐 생각은 같다. 연소득을 섞자 AUC가 0.942 → 0.719로 0.223 떨어졌다([로그](logs/analysis_shap.log) [9]).

**C. Strobl, A.-L. Boulesteix, A. Zeileis, T. Hothorn, "Bias in random forest variable importance measures: Illustrations, sources and a solution," BMC Bioinformatics 8:25, 2007.** ([PubMed 초록](https://pubmed.ncbi.nlm.nih.gov/17254353/), 본문은 받지 못해 초록만 확인)

> "We show that random forest variable importance measures are a sensible means for variable selection in many applications, but are not reliable in situations where potential predictor variables vary in their scale of measurement or their number of categories." (Abstract, Background)

변수마다 값의 종류 수가 다르면 Random Forest의 중요도를 믿기 어렵다는 지적이다. 이 과제에서 생성 규칙에 없는 나이(50가지 값)·소비 점수(99가지 값)·카드 수(9가지 값)가 MDI로 합 5.0%를 받고, 그중 값 종류가 가장 적은 카드 수가 가장 작은 1.0%를 받은 것이 이 현상이다([로그](logs/analysis_shap.log) [9]).

### Local 사례 2건

명세 기준대로 **거절 = 연체 예측 확률 0.5 이상**, **승인 = 0.5 미만(낮을수록 확실)**인 고객을 골랐다. 그리고 명세 권장대로 페르소나와 이으려고, 해당 군집에서 **군집 중심에 가장 가까운(가장 그 페르소나다운) 고객**을 골랐다.

#### 거절 케이스: 고객 #861 ("연체 반복 고위험군" 대표)

| 나이 | 연소득 | 소비 점수 | 부채 비율 | 카드 | 6개월 연체 | (실제 신용 점수) | (실제 연체) |
|---|---|---|---|---|---|---|---|
| 46 | 4,632만원 | 36 | 0.49 | 4 | **2회** | 252 | 1 (연체함) |

![거절 케이스 Waterfall](figures/shap_waterfall_reject.png)

| 변수 | SHAP | 해석 |
|---|---|---|
| 기준값 | 0.500 | 모델의 출발점 (아래 주의 참고) |
| **6개월 연체 횟수 = 2** | **+0.338** | 혼자서 거절을 만들었다 |
| 부채 비율 = 0.49 | −0.096 | 평균 이하라 조금 깎아 줌 |
| 연소득 = 4,632 | −0.085 | 평균에 가까워 조금 깎아 줌 |
| 신용카드 수, 나이, 소비 점수 | −0.010, +0.002, +0.001 | 영향 거의 없음 |
| **= 예측 연체 확률** | **0.649 → 거절** | |

**고객에게 하는 설명**: "소득과 부채는 문제가 없었습니다. **최근 6개월에 연체가 2번** 있었던 것이 거절의 거의 유일한 이유입니다(+33.8%p). 앞으로 6개월 동안 연체 없이 지내시면 재심사에서 결과가 달라질 수 있습니다." 이것이 군집 3 페르소나 그대로다: 소득·부채는 평균인데 연체 습관 하나가 위험을 만든다. 실제로 이 고객은 연체했다(`is_overdue=1`).

Force Plot으로도 저장했다: [HTML(인터랙티브)](figures/force_reject.html), [PNG](figures/force_reject.png). 빨간 화살표(연체 횟수)가 파란 화살표들(부채, 소득)을 밀어내고 0.65에서 멈춘다.

#### 승인 케이스: 고객 #6163 ("저부채 안정층" 대표)

| 나이 | 연소득 | 소비 점수 | 부채 비율 | 카드 | 6개월 연체 | (실제 신용 점수) | (실제 연체) |
|---|---|---|---|---|---|---|---|
| 47 | 4,920만원 | 51 | **0.22** | 6 | **0회** | 420 | 0 |

![승인 케이스 Waterfall](figures/shap_waterfall_approve.png)

| 변수 | SHAP | 해석 |
|---|---|---|
| 기준값 | 0.500 | |
| **6개월 연체 횟수 = 0** | **−0.181** | 깨끗한 상환 기록 |
| **부채 비율 = 0.22** | **−0.154** | 빚이 적음 |
| **연소득 = 4,920** | **−0.150** | 평균 수준이지만 기준값이 높아 − 쪽 (아래 주의 참고) |
| 소비 점수, 나이, 카드 수 | −0.006, −0.001, +0.001 | 영향 거의 없음 |
| **= 예측 연체 확률** | **0.010 → 승인** | |

**고객에게 하는 설명**: "연체 기록이 없고(−18.1%p), 부채가 소득에 비해 적어서(−15.4%p) 승인되었습니다." 세 가지 이유가 고르게 위험을 낮췄다. 소득은 평균 수준(4,920만원)인데도 승인 확률이 매우 높다. 저부채 안정층의 핵심이 "돈을 많이 버는 것"이 아니라 "**빚이 적고 연체가 없는 것**"임을 보여 준다.

Force Plot: [HTML](figures/force_approve.html), [PNG](figures/force_approve.png)

**기준값이 0.5인 이유 (주의)**: SHAP의 출발점은 "모델이 학습 데이터에서 평균적으로 내놓는 값"이다. `class_weight="balanced"`가 연체 고객에게 약 7.3배 무게를 줘서, 무게를 반영한 평균이 0.5가 되었다. 실제 연체율 12%와 다르다. 그래서 평균 소득 고객도 소득 SHAP이 −로 나오고, 예측 확률은 "실제로 연체할 확률"이라기보다 **위험 순위 점수**로 읽어야 한다([한계](#한계와-추가-실험) 참고).

### 페르소나와 SHAP 잇기

#### 군집별 평균 SHAP: 이 무리는 왜 위험/안전하게 보이나

![페르소나별 평균 SHAP](figures/shap_cluster_mean.png)

| 페르소나 (테스트 고객) | 연소득 | 부채 비율 | 6개월 연체 | 평균 예측 확률 | 거절 비율 | 실제 연체율 |
|---|---|---|---|---|---|---|
| 연체 반복 고위험군 | −0.127 | −0.042 | **+0.259** | 0.580 | **61.7%** | 39.9% |
| 고부채 5060 장년층 | −0.115 | **+0.037** | −0.103 | 0.308 | 27.8% | 14.0% |
| 고부채 2030 청년층 | **−0.172** | +0.025 | −0.094 | 0.251 | 21.0% | 12.1% |
| 저부채 안정층 | −0.121 | **−0.157** | −0.104 | 0.111 | **6.8%** | 2.5% |

(나이, 소비 점수, 카드 수는 모든 군집에서 −0.004\~−0.002)

- **고위험군**은 연체 횟수 하나(+0.259)가 위험을 만든다. 다른 군집은 연체 횟수가 모두 −0.1 근처로 위험을 낮춘다.
- **저부채 안정층**은 부채 비율(−0.157)이 다른 군집과 가장 크게 다르다. 군집화가 찾은 "저부채"라는 특징이 그대로 모델의 승인 이유가 된다.
- **장년층과 청년층**은 부채 비율이 둘 다 +지만(빚이 위험을 올림), 청년층은 소득(−0.172)이 그것을 더 많이 상쇄한다. 그래서 청년층의 거절 비율(21.0%)이 장년층(27.8%)보다 낮다. 페르소나 정의의 "소득이 받쳐 준다"가 SHAP으로 확인된다.
- 모든 군집에서 소득 SHAP이 −인 것은 기준값이 0.5로 높게 잡혀 있어서다. 군집끼리의 **상대적인 차이**로 읽는다.

#### 나머지 두 페르소나의 대표 고객

| 대표 고객 | 입력 | 예측 확률 | 가장 큰 이유 |
|---|---|---|---|
| 군집 0 #7715 (고부채 장년) | 54세, 소득 4,613, 부채 0.72, 연체 0회 | 0.120 (승인) | 연체 0회 −0.258, 소득 −0.176, **부채 +0.044** ([그림](figures/shap_waterfall_cluster0.png)) |
| 군집 1 #3083 (고부채 청년) | 28세, 소득 5,437, 부채 0.70, 연체 0회 | 0.030 (승인) | **소득 −0.314**, 연체 0회 −0.177, 부채 +0.026 ([그림](figures/shap_waterfall_cluster1.png)) |

두 사람 모두 부채가 0.7 이상이고 연체도 없다. 차이는 소득 824만원이고, 그 차이가 SHAP에서 −0.176 대 −0.314로 나타나 예측 확률이 4배(12.0% 대 3.0%) 차이 난다. 군집 2·3 대표는 위 승인·거절 케이스와 같은 고객이다([군집 2 그림](figures/shap_waterfall_cluster2.png), [군집 3 그림](figures/shap_waterfall_cluster3.png)).

### Dependence Plot 인사이트

명세의 변수 선택 기준(Summary Plot 상위 변수 1\~2개 + 비즈니스 의미가 큰 변수 1개)대로 **연소득, 6개월 연체 횟수**(상위 1, 2위)와 **부채 비율**(DSR 같은 대출 규제와 바로 이어지는 변수)을 골랐다. 가로 = 변수 값, 세로 = 그 변수의 SHAP, 점 색 = shap이 자동으로 고른 상호작용 변수다.

#### 6개월 연체 횟수

![연체 횟수 Dependence](figures/shap_dependence_overdue_count_6m.png)

| 연체 횟수 | 0회 | 1회 | 2회 | 3회 이상 |
|---|---|---|---|---|
| 평균 SHAP | −0.184 | +0.066 | +0.252 | +0.303 |
| 고객 수 | 1,208 | 604 | 162 | 26 |

- 연체가 **0회에서 1회가 되는 순간 위험이 25%p 뛴다**(−0.184 → +0.066). 연체 횟수 한 칸 중 가장 큰 변화다. 첫 연체가 가장 중요한 경고 신호다.
- 1회 → 2회에서 다시 19%p 오르고, 2회 → 3회 이상에서는 5%p만 오른다. 2회가 넘으면 이미 고위험이라 더 볼 것이 없다는 뜻으로, 은행 실무의 "연체 2회 이상 신규 대출 제한" 같은 규칙과 같은 모양이다.
- 같은 연체 횟수 안에서도 세로로 0.1\~0.2 정도 퍼져 있고, 연체 1회에서는 색(연소득)이 빨간(소득 높은) 고객이 아래쪽에 있다. **소득이 높으면 같은 연체도 덜 위험하게** 본다는 상호작용이다.

#### 연소득

![연소득 Dependence](figures/shap_dependence_annual_income.png)

| 연소득(만원) | \~2,000 | 2,000\~3,000 | 3,000\~4,000 | 4,000\~5,000 | 5,000\~6,000 | 6,000\~7,000 | 7,000\~ |
|---|---|---|---|---|---|---|---|
| 평균 SHAP | +0.332 | +0.241 | +0.041 | −0.114 | −0.268 | −0.343 | −0.380 |

- 소득이 **3,000\~4,000만원 근처에서 SHAP이 0을 지나며**, 그보다 낮으면 위험을 올리고 높으면 낮춘다. 소득 심사 기준선을 이 근처에 두는 근거가 된다.
- 2,000\~6,000만원 구간에서는 1,000만원마다 SHAP이 15\~20%p씩 크게 변하지만, 6,000만원을 넘으면 1,000만원당 4\~8%p로 줄어든다. **고소득층에서는 소득이 더 올라도 위험이 크게 줄지 않는다**(효과 포화).
- 즉 영업에서 "소득 증빙 추가 제출"이 가장 효과가 큰 고객은 소득 3,000\~5,000만원 구간이다.

#### 부채 비율 (비즈니스 변수)

![부채 비율 Dependence](figures/shap_dependence_debt_ratio.png)

| 부채 비율 | 0\~0.2 | 0.2\~0.4 | 0.4\~0.6 | 0.6\~0.8 | 0.8\~1.0 |
|---|---|---|---|---|---|
| 평균 SHAP | −0.172 | −0.146 | −0.065 | +0.057 | +0.134 |

- 부채 비율이 **0.6을 넘으면 SHAP이 +로 돌아서** 위험을 올린다. 고부채 장년·청년층(평균 0.68)이 바로 이 경계 위에 있다.
- 0.4 아래에서는 변화가 작고(−0.172 → −0.146), 0.4 위에서 가파르게 오른다. **부채를 0.9에서 0.5로 줄이면 위험이 약 20%p 내려간다**(+0.134 → −0.065). 대환대출·부채 감축 상담이 고부채 군집에 효과적인 이유다.
- 부채 비율의 전체 폭(약 0.3)은 소득(약 0.7)보다 좁다. 부채만으로 거절되는 고객은 드물고, 소득이 낮거나 연체가 있을 때 위험을 한 번 더 키우는 역할이다.

#### 원 논문에서: Friedman (2001), 부분 의존 그림

**J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," Annals of Statistics 29(5), 1189–1232, 2001.** ([사본](https://cafri-labs.github.io/lab-manual/papers/gbm_1.pdf))

> "It is therefore useful to be able to view the partial dependence of the approximation F̂(x) on selected small subsets of the input variables." (Section 8.2, p. 1219)

변수가 많으면 모델 전체를 그릴 수 없으니, 변수 한두 개에 대한 "부분 의존"만 그려 보자는 제안이다. 이 과제의 [Dependence Plot](#dependence-plot-인사이트)이 이 생각의 후손이다. 차이는 부분 의존 그림이 **평균 곡선 하나**인 반면, SHAP Dependence Plot은 **고객마다 점 하나**를 찍어 같은 연체 횟수에서도 고객마다 몫이 다른 것(상호작용)을 보여 준다는 점이다.

**숫자로 비교하기: 부분 의존 vs SHAP Dependence (연체 횟수)**

부분 의존은 이렇게 계산한다. 테스트 고객 2,000명 **모두의** 연체 횟수를 0회로 바꿔 놓고 예측 확률을 평균한다. 다음에는 모두 1회로, 2회로, 3회로 바꿔 같은 일을 한다. 다른 5개 변수는 고객마다 원래 값 그대로다. 이 저장소의 모델(`artifacts/model.joblib`)로 직접 계산했다.

| 모두의 연체 횟수를 | 0회로 | 1회로 | 2회로 | 3회로 |
|---|---|---|---|---|
| 평균 예측 확률 (부분 의존) | 14.8% | 36.2% | 56.9% | 65.1% |
| 한 칸 올릴 때 변화 | | +21.4%p | +20.7%p | +8.2%p |

| 연체 횟수 (실제 값) | 0회 | 1회 | 2회 | 3회 이상 |
|---|---|---|---|---|
| 평균 SHAP (위 표) | −0.184 | +0.066 | +0.252 | +0.303 |
| 한 칸 올라갈 때 변화 | | +24.9%p | +18.6%p | +5.1%p |

두 숫자는 출발점이 다르다. 부분 의존은 확률 자체(14.8%, 36.2%, …)이고, SHAP은 기준값 0.500에서 얼마나 밀었나다. 그래서 **한 칸 올릴 때의 변화**끼리 비교한다. 둘 다 0 → 1회, 1 → 2회에서 크게(약 20%p) 오르고 2 → 3회에서 작게(5\~8%p) 오른다. 같은 모양이다.

차이는 보여 주는 양이다. 부분 의존은 2,000명을 평균한 **숫자 4개**(곡선 하나)뿐이다. SHAP Dependence Plot은 고객마다 점 하나, **점 2,000개**를 찍는다. 그래서 위 그림처럼 같은 연체 1회 고객 안에서도 소득이 높은 고객은 몫이 작다는 것(상호작용)이 보인다. 평균 곡선에서는 이 흩어짐이 평균 속에 묻힌다.

계산 방법 (테스트 고객 `test`, 모델 `model`, 변수 목록 `FEATURES`는 [`src/analysis_shap.py`](src/analysis_shap.py)와 같음):

```python
for v in [0, 1, 2, 3]:
    X = test[FEATURES].copy()
    X["overdue_count_6m"] = v              # 모두의 연체 횟수를 v로
    print(v, model.predict_proba(X)[:, 1].mean())
```

### 실행 제언

| 대상 | 메시지 | 액션 | 근거 |
|---|---|---|---|
| **연체 반복 고위험군** (9.6%) | "연체를 멈추면 한도가 돌아옵니다" | 신규 대출·한도 상향 보류, 연체 상환 분할 프로그램, 자동이체 등록 유도, 6개월 무연체 시 자동 재심사 | 실제 연체율 38.9%, 연체 횟수 SHAP +0.26 |
| **고부채 5060 장년층** (27.5%) | "흩어진 빚을 하나로 묶어 이자를 줄이세요" | 대환대출(부채 통합), 부채 감축 상담, 신규 대출은 부채 비율 0.6 이하일 때만 | 부채 0.68이 SHAP이 +로 넘어가는 0.6보다 높음, 소득 최저 |
| **고부채 2030 청년층** (29.2%) | "소득이 오르는 만큼 한도도 함께 오릅니다" | 소액·단기 상품부터 시작, 부채 관리 알림, 소득 증빙 갱신 시 한도 단계 상향 | 소득 SHAP −0.172가 부채 위험을 상쇄, 거절 비율 21.0% |
| **저부채 안정층** (33.7%) | "우수 고객 전용 혜택" | 프리미엄 카드, 대출 한도 상향 제안, 장기 거래 우대 금리 | 실제 연체율 2.9%, 부채 SHAP −0.157 |
| 전체: **연체 1회 고객** | "첫 연체 직후 안내" | 연체 1회 발생 즉시 알림·상담 (2회가 되기 전에) | 0회 → 1회에서 SHAP이 25%p 뜀 |
| 전체: **거절 고객** | 거절 사유 상위 3개를 숫자로 안내 | [`src/app.py`](src/app.py)의 문장 생성(Waterfall 상위 3개)을 심사 화면에 붙임 | 규제 대응: 개별 거절 사유 설명 |

**리스크 관리 원칙**: 나이·소비 점수·카드 수는 판정에서 몫이 합쳐 3.2%뿐이고(SHAP 비중) 생성 규칙에도 없어서 심사 사유로 말하지 않는다. 거절 사유는 행동으로 바꿀 수 있는 세 변수(소득 증빙, 연체 기록, 부채 비율)로만 안내한다.

#### 원 논문에서: Wachter 외 (2017), Ustun 외 (2019)

위 표의 마지막 줄(거절 사유 안내)과 리스크 관리 원칙은 "왜 거절했나" 다음 질문인 "**무엇을 바꾸면** 승인되나"로 이어진다. 이 질문을 직접 다룬 두 논문이다.

**S. Wachter, B. Mittelstadt, C. Russell, "Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR," arXiv:1711.00399, 2017.** ([arXiv](https://arxiv.org/abs/1711.00399))

> "You were denied a loan because your annual income was £30,000. If your income had been £45,000, you would have been offered a loan." (Section II, arXiv판 p. 5)

SHAP은 "연체 횟수가 확률을 +0.338 올렸다"고 말하지만, "무엇을 바꾸면 승인되나"는 말하지 않는다. 반사실 설명은 바로 그 질문에 답한다. 이 저장소의 [대시보드 점검](#보너스-1-인터랙티브-대시보드-streamlit)에서 다른 값은 그대로 두고 연체만 0회 → 2회로 바꾸면 1.5%(승인) → 63.1%(거절)가 됐다. 거꾸로 읽으면 "연체가 0회였다면 승인됐을 것"이라는 반사실 문장이다([로그](logs/check_app.log)).

**B. Ustun, A. Spangher, Y. Liu, "Actionable Recourse in Linear Classification," FAT\* 2019.** ([arXiv](https://arxiv.org/abs/1809.06514))

> "In the context of machine learning, we define recourse as the ability of a person to obtain a desired outcome from a fixed model." (Section 1, p. 1)

"recourse"는 고정된 모델에서 사람이 스스로 원하는 결과(승인)를 얻을 수 있는 능력이다. 초록은 이를 소득처럼 **바꿀 수 있는 변수**만 바꿔서 얻는 것으로 정하고, 나이나 결혼 여부처럼 바꿀 수 없는 변수와 구분한다. 바꿀 수 있는 것만으로 승인에 이르는 길이 있는지 따진다. 이 저장소가 위 리스크 관리 원칙에서 "거절 사유는 행동으로 바꿀 수 있는 세 변수(소득 증빙, 연체 기록, 부채 비율)로만 안내한다"고 정한 것과 같은 방향이다. 다만 이 논문은 선형 모델을 대상으로 정수 계획법으로 푸는 방법이라, 이 저장소의 Random Forest에 바로 쓰지는 않았다.

### 한계와 추가 실험

| 한계 | 숫자 | 영향과 대응 |
|---|---|---|
| **군집 구조가 약하다** | Silhouette 0.13, PCA 두 축 34.6% | 생성 코드가 6개 변수를 서로 독립적으로 만들어(상관 최대 0.031) 원래 무리가 없다. 군집은 "자연스러운 고객 무리"가 아니라 **고객 공간을 나눈 구역**으로 읽어야 한다. 경계 근처 고객은 어느 페르소나로 보내도 큰 차이가 없다 |
| **나이로 나뉜 군집** | 나이 SHAP 비중 1.0% | 군집 0과 1은 위험과 무관한 나이로 갈렸다. 리스크 전략은 같이, 마케팅만 나눈다 |
| **확률이 부풀려짐** | 기준값 0.50, 고위험군 예측 평균 0.58 vs 실제 39.9%, 거절 비율 21.9% vs 실제 연체율 12% | `class_weight="balanced"` 때문이다. 순위(AUC)는 좋지만 확률 값 자체는 과장되어 있다. 실제 서비스라면 `CalibratedClassifierCV`로 확률을 보정하고, 목표 거절 비율에 맞춰 임계값을 다시 정해야 한다 |
| **credit_score를 입력에서 뺌** | 넣으면 AUC 0.9845, F1 0.8889, 그러나 SHAP 비중의 **70.6%**가 credit_score | 성능은 오르지만 "점수가 낮아서 거절"이라는 순환 설명이 된다. 설명이 목적인 이 과제에서는 빼는 것이 맞다고 판단했다([로그](logs/analysis_shap.log)의 [8]) |
| **SHAP은 인과가 아니다** | | "소득이 오르면 연체가 줄어든다"는 모델의 계산 방식이지 실험으로 증명된 인과가 아니다. 이 데이터는 생성 규칙이 실제로 그래서 맞아떨어졌을 뿐이다 |
| **A5-1 모델을 직접 쓰지 않음** | | 같은 방식으로 다시 학습했다. A5-1 완료 후 그 모델을 `artifacts/model.joblib`의 `model` 자리에 넣으면 `src/analysis_shap.py`의 SHAP 부분을 그대로 쓸 수 있다 |
| **가상 데이터** | 10,000명, 변수 6개 | 실제 고객 데이터는 변수끼리 얽혀 있어(소득과 나이, 부채와 카드 수) 군집이 더 뚜렷하고 SHAP 해석도 더 복잡해진다. [데이터셋](#데이터셋) 절의 공개 신용 데이터로 같은 파이프라인을 돌려 비교해 볼 수 있다 |

### 이 과제의 한계를 푸는 후속 방법

위 표의 각 한계에 대해, 그 한계를 직접 다루는 후속 방법을 짝지었다. 이 저장소에서는 실행하지 않았다.

| 이 과제의 한계 (숫자) | 후속 방법 | 대표 | 무엇을 해 주나 | 정직한 한계 |
|---|---|---|---|---|
| SHAP은 인과가 아니다 | 인과 Shapley 값 | Heskes 외 2020 ([arXiv](https://arxiv.org/abs/2011.01625)) | 변수 사이의 원인-결과 그래프를 주면, 그 구조를 반영해 몫을 나눈다 | 인과 그래프를 사람이 알아야 한다. 이 데이터는 생성 규칙을 알지만 실제 금융 데이터는 모른다 |
| path와 interventional에서 부호가 바뀜 (연소득 −0.085 vs +0.047) | 목적에 맞는 가치 함수 선택 | Chen 외 2020, Janzing 외 2019 | 대출 거절 설명에는 "모델에 충실한" interventional을 쓰라는 근거 | 기준 고객(배경 데이터)을 누구로 할지는 여전히 사람이 정한다 |
| SHAP은 "무엇을 바꾸면 되나"를 말하지 않음 | 반사실 설명, Actionable Recourse | Wachter 외 2017, Ustun 외 2019 | 승인에 이르는 최소 변화(예: 부채 비율 0.49 → 얼마)를 찾아 준다 | 반사실은 여러 개일 수 있고, 현실에서 실행 가능한지(소득을 한 달에 올릴 수 있나)는 따로 따져야 한다 |
| 변수 중요도가 모델마다 다를 수 있음 | Model Class Reliance | Fisher 외 2019 ([JMLR](http://www.jmlr.org/papers/v20/18-760.html)) | 성능이 비슷한 **여러 모델** 전체에서 변수 중요도의 범위를 준다 | 계산이 무겁다. 이 과제는 RF·GB·HistGB 3개로 비중이 ±4%p 안인 것만 확인했다 ([Random Forest vs Gradient Boosting](#random-forest-vs-gradient-boosting)) |
| 군집 구조가 약함 (Silhouette 0.13) | 밀도·그래프·딥 군집 | DBSCAN, 스펙트럴, DEC | 둥글지 않은 덩어리, 좌표가 맞지 않는 데이터에서 군집을 찾는다 | 덩어리가 원래 없는 데이터에서는 어떤 방법도 덩어리를 만들지 못한다. 보너스 2의 DBSCAN이 군집 1개로 끝난 것이 그 예다 |

### 운영 모니터링과 재학습

배포한 뒤에는 고객의 모습(분포)이 바뀐다. 모델은 학습 때의 세상만 알기 때문에, **무엇을 언제 확인하고 언제 다시 학습할지**를 미리 정해 둬야 한다. [`src/monitoring.py`](src/monitoring.py)로 '다음 달 신청 고객 2,000명'을 [`src/data_gen.py`](src/data_gen.py)와 같은 규칙으로 만들고, 숫자를 바꾼 4가지 시나리오에서 아래 규칙이 실제로 경보를 울리는지 시험했다([로그](logs/monitoring.log)).

**모니터링 지표와 경보 기준**

| 지표 | 언제 알 수 있나 | 계산 | 주의 | 경보 → 조치 |
|---|---|---|---|---|
| 입력 변수 PSI | 신청 즉시 (매주) | 학습 데이터를 10칸으로 나눠 칸별 비율 차이를 더함 | 0.10 이상 | **0.25 이상** → 원인 조사, SHAP 상위 변수면 재학습 검토 |
| 예측 확률 PSI | 신청 즉시 (매주) | 같은 방법, 예측 확률에 적용 (기준은 모델이 처음 본 테스트 고객의 예측) | 0.10 이상 | 0.25 이상 → 임계값·보정 재검토 |
| 거절 비율 | 신청 즉시 (매일) | 예측 확률 0.5 이상 비율 | | 기준 21.9%에서 **±5%p** → 심사팀 알림, 임계값 재검토 |
| KS 검정 (상위 3변수) | 신청 즉시 | 두 분포의 누적 차이 최대값 D | | PSI 보조 확인용 (표본이 크면 작은 차이도 p가 작아져 단독 경보로는 안 씀) |
| SHAP 비중 | 신청 즉시 (매월) | 변수별 평균 \|SHAP\| 비중 | | 기준 대비 **±10%p** → 설명(거절 사유 문구) 점검 |
| AUC | **6개월 뒤** (연체 여부가 확정돼야) | 정답과 비교 | | 기준 0.942에서 **0.03 넘게 하락** → 재학습 |

**시나리오 결과**

![시나리오별 PSI](figures/monitoring_psi.png)

| 시나리오 (바꾼 것) | 가장 큰 변수 PSI | 예측 PSI | 거절 비율 | 실제 연체율 | AUC | 경보 |
|---|---|---|---|---|---|---|
| A 평소 (변화 없음) | 0.010 | 0.008 | 22.7% (+0.8%p) | 11.8% | 0.9469 | 없음 ✅ |
| B 경기 침체 (평균 소득 5,000 → 4,300, 연체 평균 0.5 → 0.8회) | 소득 0.126, 연체 0.101 (주의) | 0.185 (주의) | **39.5% (+17.6%p)** | 22.5% | 0.9238 (−0.018) | **거절 비율** |
| C 규칙 변화 (신용 점수에서 부채의 무게 100 → 200) | 0.009 | 0.007 | 20.3% (−1.6%p) | 11.9% | 0.9353 (−0.007) | **없음** ⚠️ |
| D 청년 고객 유입 (나이 20\~34세만) | **나이 5.79** | 0.011 | 20.9% (−0.9%p) | 11.3% | 0.9521 | **나이 PSI** |

![거절 비율과 AUC](figures/monitoring_metrics.png)

**결과 해석**
1. **A(평소)에서 경보가 없었다.** 같은 규칙으로 새로 뽑은 고객은 PSI가 모두 0.01 이하다. 기준값이 너무 예민하지 않다는 확인이다.
2. **B(경기 침체)는 거절 비율이 먼저 울렸다.** 소득·연체 PSI는 "주의"(0.10\~0.13)에 그쳤지만, 두 변수가 모두 위험 쪽으로 움직여 거절이 21.9% → 39.5%로 뛰었다. 실제 연체율도 12% → 22.5%로 올라 모델이 틀린 것은 아니다(AUC 0.924). 이때 할 일은 모델 교체보다 **임계값과 한도 정책 재검토**다. 새 정답으로 재학습하면 AUC 0.9238 → 0.9333(+0.0095), 거절 39.5% → 32.8%가 됐다.
3. **C(규칙 변화)는 아무 경보도 울리지 않았다. 예상 밖의 결과다.** 고객 분포는 그대로고 "부채가 연체에 미치는 힘"만 두 배가 됐기 때문에, 입력과 예측만 보는 PSI·거절 비율·SHAP 비중은 변화를 볼 수 없다. AUC도 0.007만 떨어져 0.03 기준에 못 미쳤다. 그런데 재학습하면 AUC가 0.9353 → **0.9531(+0.018)**로 오르고, 부채 비율의 SHAP 비중이 22% → **37.8%**로 바뀌어 거절 사유 설명 자체가 달라진다. **분포 감시만으로는 '규칙이 바뀐 것(concept drift)'을 잡을 수 없다**는 뜻이므로, 경보와 상관없이 정기 재학습을 둔다.
4. **D(청년 유입)는 나이 PSI 5.79로 크게 울렸지만 모델에는 영향이 없었다.** 모델이 나이를 쓰지 않아(SHAP 1.0%) 예측 PSI 0.011, AUC 0.952로 멀쩡하다. 경보의 무게는 **그 변수의 SHAP 비중으로 가려야** 한다. 대신 군집(페르소나) 구성은 바뀌므로 마케팅 전략은 다시 본다.

**운영 정책 (위 결과로 정한 것)**

| 주기 | 할 일 | 근거 |
|---|---|---|
| 매일 | 거절 비율 확인, ±5%p면 심사팀 알림 | B에서 가장 먼저 반응한 지표 |
| 매주 | 입력 6개·예측 확률 PSI, 0.25 이상이면 원인 조사. SHAP 상위 3변수(소득·연체·부채)의 경보만 재학습 검토로 연결 | D: 모델이 안 쓰는 변수의 경보는 모델 위험이 아님 |
| 매월 | SHAP 비중 비교, 거절 사유 문구 점검 | 설명이 바뀌면 고객 안내도 바뀌어야 함 |
| 분기 (정답이 쌓이면) | 최근 6개월 정답으로 **도전 모델(challenger)**을 학습해 현재 모델과 같은 기간 데이터로 비교, AUC가 더 높고 확률 보정이 더 맞으면 교체 | C: 경보 없이도 재학습이 AUC +0.018 |
| 즉시 | 경보가 2주 연속이거나 AUC가 0.03 넘게 하락하면 임시 재학습 + 임계값 재설정 | |
| 재학습할 때마다 | 이 저장소의 SHAP 검산(덧셈 성질), 노이즈 변수 SHAP 비중, 군집 재계산을 다시 실행해 설명이 여전히 맞는지 확인 | 설명 가능성 유지 |

한계: 시나리오는 생성 규칙을 알고 숫자를 바꾼 가상 실험이다. 실제로는 정답(연체)이 6개월 늦게 오고, 거절한 고객의 연체 여부는 영영 알 수 없다(거절 편향). 그래서 실제 운영에서는 일부 경계 고객을 승인해 정답을 모으는 방식도 함께 쓴다.

## 보너스 과제

### 보너스 1. 인터랙티브 대시보드 (Streamlit)

```bash
uv run streamlit run src/app.py
```

- 왼쪽에서 고객 정보 6개를 입력하면 **연체 예측 확률, 판정(0.5 이상 거절), 가까운 페르소나**가 나오고, 이유 상위 3개를 문장("6개월 연체 횟수 = 2 이(가) 연체 확률을 33.5%p 올렸습니다")과 Waterfall Plot으로 보여 준다.
- 모델과 군집은 `artifacts/`에서 읽고, SHAP은 입력이 바뀔 때마다 TreeExplainer로 계산한다.
- 브라우저 없이 [`src/check_app.py`](src/check_app.py)(Streamlit AppTest)로 3가지 입력을 넣어 점검했다([로그](logs/check_app.log)).

| 입력 | 연체 예측 확률 | 판정 | 페르소나 | 가장 큰 이유 |
|---|---|---|---|---|
| 기본값 (40세, 소득 5000, 부채 0.5, 연체 0회) | 1.5% | 승인 | 고부채 2030 청년층 | 연체 0회 −21.2%p |
| 연체만 2회로 변경 | 63.1% | 거절 | 연체 반복 고위험군 | 연체 2회 +33.5%p |
| 연체 2회 + 소득 2500 + 부채 0.9 | 95.6% | 거절 | 연체 반복 고위험군 | 소득 +18.6%p, 연체 +17.1%p, 부채 +9.4%p |

두 번째 줄은 다른 조건이 같을 때 연체 2회만으로 1.5% → 63.1%가 되어, Dependence Plot의 "0회 → 2회 계단"을 한 고객으로 다시 보여 준다. 세 번째 줄에서는 연체의 몫이 33.5%p → 17.1%p로 줄었다. 확률이 이미 100%에 가까워 더 올라갈 여지가 적으니, 세 이유가 위험을 나눠 가진다.

### 보너스 2. 군집화 알고리즘 비교

[`src/analysis_cluster_compare.py`](src/analysis_cluster_compare.py)에서 같은 고객 3,000명 표본(Hierarchical은 고객 쌍마다 거리를 저장해 메모리가 n²로 늘어서 표본 사용)에 세 방법을 적용했다.

![세 방법 비교](figures/compare_methods_pca.png)

| 방법 | 군집 수 | 노이즈 | Silhouette | K-Means와 ARI |
|---|---|---|---|---|
| K-Means | 4 | 0% | **0.1264** | 1 |
| Hierarchical (Ward) | 4 | 0% | 0.0788 | 0.3767 |
| DBSCAN (eps=1.5, min_samples=12) | 1 | 3.4% | 계산 불가 (군집 1개) | 0.0395 |

**Hierarchical (Ward)**
- [덴드로그램](figures/compare_dendrogram.png)에서 마지막 8번 합칠 때의 높이가 53.6, 53.2, 45.7, 38.2, …로 고르게 줄어든다. "여기서 자르라"는 큰 계단이 없어, K-Means의 Elbow와 같은 결론(자연스러운 K 없음)이다.
- K=4로 자르면 K-Means와 비슷한 고위험군(연체 1.69회, 실제 연체율 21.9%)과 저부채군(1.5%)이 나온다. 하지만 고위험군에 연체 0\~1회 고객이 섞여 K-Means(38.9%)보다 흐리다. 두 방법의 고위험군은 절반 정도 겹친다(Jaccard 0.510). ARI 0.38은 "비슷한 방향이지만 경계가 꽤 다르다"는 뜻이다.
- Ward는 한 번 합친 무리를 다시 나누지 않아서, 초반의 작은 선택이 끝까지 남는다. 덩어리가 없는 데이터에서는 그 영향이 커서 Silhouette이 K-Means보다 낮다.

**DBSCAN**
- [k-거리 그래프](figures/compare_dbscan_kdistance.png)에 뚜렷한 꺾임이 없다. eps가 1.2 이하면 노이즈가 12% 이상이고, 1.4에서는 군집 3개·노이즈 5.6%지만 큰 군집 하나(1,835명)가 대부분을 차지하며, 1.6 이상이면 전부 한 덩어리가 된다. 밀도가 고르게 퍼진 데이터라 "빽빽한 곳"이 따로 없기 때문이다.
- 흥미로운 점: eps=1.2에서는 큰 군집 두 개가 **연체 0회(1,811명)와 1회(809명)**로 정확히 나뉘었다(나머지는 연체 2회인 20명의 작은 군집과 노이즈 360명). 연체 횟수는 0, 1, 2처럼 띄엄띄엄한 값이라 같은 횟수끼리 "층"을 이뤄 밀도가 이어지기 때문이다.
- eps=1.5에서 노이즈로 빠진 101명은 평균 연체 2.46회, 실제 연체율 37.6%였다. DBSCAN은 **고위험 고객을 "이상치"로 찾아내는** 용도로는 쓸모가 있다.

**언제 무엇을 쓰나**: 이 데이터처럼 덩어리가 없고 영업용 구역을 나누는 것이 목적이면 K-Means가 가장 안정적이고 해석하기 쉽다. 계층 구조(대분류 → 소분류)가 필요하거나 데이터가 작으면 Hierarchical, 밀도 차이가 뚜렷하거나 이상 고객을 골라내야 하면 DBSCAN이 맞다.

## 실제 프레임워크와 비교

이 과제는 scikit-learn과 shap을 **사용**했다. 그 라이브러리 안에서 실제로 일어나는 일을 직접 구현과 다른 선택지에 비교해 봤다([`src/framework_compare.py`](src/framework_compare.py), [로그](logs/framework_compare.log)). 시간은 이 컴퓨터에서 잰 값이라 자릿수만 본다.

![프레임워크 비교](figures/framework_compare.png)

### K-Means: 직접 구현 vs scikit-learn

| 방법 | 시작점 | inertia (10번) | 반복 횟수 | 시간 | 분석 결과와 같은 정도 (ARI) |
|---|---|---|---|---|---|
| 직접 구현 ([`src/simple_kmeans.py`](src/simple_kmeans.py), NumPy 30줄) | 무작위 고객 4명, 1번 | 평균 43,712 (43,138\~44,292) | 33\~103 | 0.09초 | 0.33 |
| 직접 구현 × 10번 중 최선 | 위를 10번 | **43,138** | 61 | 0.90초 | 0.93 |
| sklearn `init="random", n_init=1` | 무작위 1번 | 평균 43,692 (43,188\~44,427) | 32\~56 | 0.04초 | 0.17 |
| sklearn `init="k-means++", n_init=1` | k-means++ 1번 | 평균 43,687 (43,163\~44,241) | 21\~63 | 0.04초 | 0.19 |
| **sklearn `k-means++`, `n_init=10`, lloyd (분석에 씀)** | k-means++ 10번 중 최선 | **43,140** | 40 | 0.20초 | 1.00 |
| sklearn `k-means++`, `n_init=10`, elkan | 같음 | 43,140 | 40 | 0.34초 | 1.00 |

| | 직접 구현 | scikit-learn `KMeans` 안에서 일어나는 일 |
|---|---|---|
| 시작점 | 고객 K명을 무작위로 | **k-means++**: 첫 중심은 무작위, 다음 중심은 이미 고른 중심에서 먼 고객일수록 뽑힐 확률을 높인다 |
| 몇 번 시도 | 1번 | `n_init=10`번 해서 inertia가 가장 작은 것 |
| 반복 계산 | 고객 × 중심 거리 표 전체를 매번 계산 | Lloyd: 같은 일을 C(Cython)로 묶음 단위·여러 스레드로. Elkan: 삼각부등식으로 확실히 안 바뀌는 거리 계산을 건너뜀 |
| 멈춤 조건 | 배정이 하나도 안 바뀔 때 | 중심 이동량이 `tol=1e-4` 아래로 떨어지면 (그래서 반복이 더 짧다) |

**결과 해석**
1. **같은 알고리즘이면 거의 같은 곳에 도착한다.** 직접 구현 10번 중 최선(43,138)과 sklearn(43,140)의 차이는 2.6, 비율로 0.006%다. 두 결과의 ARI는 0.93으로 거의 같은 나눔이다. 완전히 같지 않은 것은 경계 고객 일부가 다르게 배정된 서로 다른 지역 최소이기 때문인데, 품질(inertia)은 사실상 같다.
2. **시작점 한 번만으로는 불안정하다.** 직접 구현이든 sklearn이든 한 번만 돌리면 ARI가 0.17\~0.33이다. 무리가 뚜렷하지 않은 데이터라 시작점마다 다른 지역 최소에 멈춘다. 이 과제에서는 `n_init=10`이 사실상 필수다. k-means++도 1번만 돌리면 결과의 질이 무작위 시작과 비슷했다(10번 평균 inertia 43,687 vs 43,692). k-means++는 무리가 뚜렷할 때 좋은 시작점을 잘 찾는데, 이 데이터에는 뚜렷한 무리가 없다.
3. **Elkan이 오히려 약 1.8배 느렸다**(0.34초 vs 0.20초). Elkan은 무리가 서로 멀리 떨어져 있을 때 계산을 많이 건너뛴다. 이 데이터처럼 경계가 붙어 있으면 건너뛸 것이 적고 추가 기록 비용만 든다. sklearn 기본값이 lloyd인 이유와 같다.
4. **속도**: sklearn 1회 약 0.04초 vs 직접 구현 1회 0.09초([logs/framework_compare.log](logs/framework_compare.log)). 같은 계산을 C로 묶어서 한 결과다. 시간은 컴퓨터 상태에 따라 달라진다.

#### 원 논문에서: Arthur & Vassilvitskii (2007), Elkan (2003)

위 표에서 sklearn이 직접 구현과 다르게 하는 두 가지(시작점 k-means++, 계산 건너뛰기 Elkan)의 출처다.

**D. Arthur, S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding," SODA 2007.** ([저자 사본](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf))

> "Choose the next center ci, selecting ci = x′ ∈ X with probability D(x′)² / Σ D(x)²." (Section 2.2, p. 3, Step 1b; 분수 기호만 한 줄로 옮김)

D(x)는 고객 x에서 이미 고른 중심 중 가장 가까운 것까지의 거리다. 거리의 **제곱**에 비례해 다음 중심을 뽑으니, 먼 고객일수록 뽑히기 쉽다. 예를 들어 이미 고른 중심에서 거리 1, 2, 3인 고객 세 명이면 뽑힐 확률은 1 : 4 : 9다. 이 과제에서는 k-means++를 1번만 써도 무작위 시작과 품질이 같았다(10번 평균 inertia 43,687 vs 43,692, 위 결과 2). 먼 점을 고르는 장치는 무리가 서로 떨어져 있을 때 힘을 쓰는데, 이 데이터에는 떨어진 무리가 없기 때문이다.

**C. Elkan, "Using the Triangle Inequality to Accelerate k-Means," ICML 2003.** ([AAAI 사본](https://cdn.aaai.org/ICML/2003/ICML03-022.pdf))

> "If a point is far away from a center, it is not necessary to calculate the exact distance between the point and the center in order to know that the point should not be assigned to this center." (Section 1, p. 1)

확실히 먼 중심은 거리를 다시 재지 않고 건너뛴다. 초록은 이 방법이 군집 수가 늘수록 더 효과적이라고 적었다. 이 과제는 군집 4개에 경계가 붙어 있어 건너뛸 것이 적었고, 그래서 elkan이 lloyd보다 느렸다([로그](logs/framework_compare.log) [1]).

### SHAP 계산 방법과 중요도 방법

| 방법 | 어떻게 계산하나 | 고객 1명 시간 | 정확도 (고객 20명) | 언제 |
|---|---|---|---|---|
| **TreeExplainer, path (분석에 씀)** | 나무 길을 따라가며, 모르는 변수는 "학습 때 각 가지로 간 고객 비율"로 나눔 | **0.006초** | 덧셈 오차 1.3e-15 | 나무 모델의 기본 |
| TreeExplainer, interventional (배경 100명) | 모르는 변수를 배경 고객 100명의 실제 값으로 바꿔 넣어 평균 | 0.043초 | 덧셈 오차 2.6e-5 | "평균 고객"을 직접 정하고 싶을 때 |
| KernelExplainer (배경 100명) | 어떤 모델이든 됨. 변수를 켜고 끈 조합 2,060개를 만들어 예측을 돌리고 가중 회귀로 맞춤 | 0.129초 (path의 20배) | interventional과 최대 차이 **0.0015** | 나무가 아닌 모델(신경망, SVM) |
| 트리 기본 중요도 (MDI) | 학습 때 분기마다 불순도 감소를 더함 | 공짜 (학습 때 계산됨) | 노이즈 변수에 5.0% | 빠른 훑어보기 |
| Permutation Importance | 변수 하나를 섞어 AUC 하락을 잼 | 변수당 10번 예측 | 노이즈 변수에 0.2% | 변수 선택 |

**결과 해석**
1. **Kernel은 변수가 6개라 거의 정확했다.** 변수 조합이 2⁶ = 64가지뿐이라 2,060번 샘플링이면 모든 조합을 다 본다. 변수가 20개면 조합이 100만 가지라 근사 오차와 시간이 크게 늘어난다. 2,000명 전부 Kernel로 하면 약 4분, path TreeExplainer는 약 8초다.
2. **같은 TreeExplainer라도 "평균 고객"을 누구로 보느냐에 따라 값이 달라진다 (예상 밖).** 고객 #861의 연소득 SHAP이 path는 **−0.085**, interventional은 **+0.047**로 부호가 반대다. 계산 오차가 아니라 비교 기준이 달라서다.
   - path의 기준: `class_weight`로 연체 고객에게 7.3배 무게를 준 학습 고객. 이 무게를 반영한 평균 연소득은 **4,171만원**, 기준값 0.500.
   - interventional의 기준: 무게 없는 배경 고객 100명. 평균 연소득 **5,281만원**, 기준값 0.191.
   - 고객 #861의 연소득 4,632만원은 첫 기준보다는 높고(위험 ↓) 두 번째 기준보다는 낮다(위험 ↑).
   - 그래서 고객에게 설명할 때는 **"누구와 비교해서"**를 함께 말해야 한다. 이 저장소의 설명은 모두 path 기준(기준값 0.500)이다. 연체 횟수는 두 방법 모두 가장 큰 거절 이유였다(+0.338 / +0.410).
3. **MDI·Permutation·SHAP의 차이**는 [트리 기본 중요도와 SHAP 비교](#트리-기본-중요도와-shap-비교)에 정리했다.

#### 원 논문에서: Chen 외 (2020), Janzing 외 (2019)

결과 2의 "누구와 비교해서" 문제는 SHAP 다음 세대 논문들이 직접 다룬 주제다.

**H. Chen, J. D. Janizek, S. Lundberg, S.-I. Lee, "True to the Model or True to the Data?," 2020.** ([arXiv](https://arxiv.org/abs/2006.16234))

> "Applicants who have been denied loans may want an explanation for why they were denied, and to understand what they would have to change to receive a loan" (Section 4.1, p. 4)

바로 이 과제와 같은 대출 거절 상황을 예로 들어, 이때는 은행이 쓰는 **그 모델의 계산**에 충실한 설명(interventional)이 맞다고 주장했다. 반대로 데이터 속 변수들의 관계에 충실한 설명이 필요한 경우(예: 생물학 연구)에는 관측 분포 방식이 맞다고 했다. 이 저장소는 path 방식(학습 고객이 각 가지로 간 비율로 빈칸을 채움, 기준값 0.500)으로 설명했고, interventional로 바꾸면 고객 #861의 연소득 SHAP이 −0.085 → +0.047로 부호가 바뀐다(위 결과 2). 이 과제는 변수끼리 상관이 거의 없어(최대 0.031) 두 방식의 차이는 대부분 **기준 고객을 누구로 잡았나**(class_weight 무게 반영 여부)에서 나온다. 실제 고객 안내에 쓴다면 이 논문의 주장대로 interventional을 쓰고 기준 고객을 "실제 신청 고객 평균"으로 밝히는 것이 더 맞다.

D. Janzing, L. Minorics, P. Blöbaum, "Feature relevance quantification in explainable AI: A causal problem," 2019([arXiv](https://arxiv.org/abs/1910.13413))도 같은 질문을 인과 관점에서 다뤄, 빠진 변수를 조건부가 아니라 **조건 없는 평균**(interventional)으로 채우는 것이 개념상 맞다고 결론지었다(초록에서 확인).

### Random Forest vs Gradient Boosting

| 모델 | 만드는 방식 | AUC | F1 | 거절 비율 | 학습 시간 | SHAP 비중 (연소득 · 연체 · 부채 · 나머지 3개) |
|---|---|---|---|---|---|---|
| **Random Forest (분석에 씀)** | 깊이 8까지의 나무 200그루를 **따로따로** 만들어 평균 | 0.9422 | 0.611 | 21.9% | 0.55초 | 45 · 29 · 22 · **3** |
| GradientBoosting (sklearn) | 얕은 나무(깊이 4) 300그루를 **차례로**, 앞 나무가 틀린 만큼을 다음 나무가 고침 | 0.9435 | 0.632 | 19.5% | 2.3초 | 44 · 26 · 23 · 7 |
| HistGradientBoosting (sklearn) | 위와 같지만 값을 최대 255칸으로 묶어 빠르게 (LightGBM 방식) | **0.9454** | 0.631 | 20.2% | 0.35초 | 45 · 27 · 21 · 7 |

공통 조건: 같은 학습 8,000 / 테스트 2,000, 연체에 7.32배 무게, 임계값 0.5. Boosting의 SHAP은 log-odds 단위라 크기 대신 비중(%)만 비교했다.

XGBoost, LightGBM은 명세가 쓰지 말라고 한 외부 라이브러리라 설치·실행하지 않았다. 같은 Gradient Boosting 계열은 scikit-learn 안의 두 모델로 비교했다. HistGradientBoosting은 LightGBM과 같은 히스토그램 방식(값을 칸으로 묶어 분기점 후보를 줄임)을 쓴다.

**결과 해석**
1. **성능 차이는 작다.** AUC 차이가 약 0.003이다(0.9422 \~ 0.9454). 데이터가 단순한 규칙(소득·연체·부채의 덧셈)으로 만들어져 어떤 나무 모델이든 그 규칙을 거의 다 찾는다.
2. **판단 근거도 같다.** 세 모델 모두 연소득 > 연체 횟수 > 부채 비율 순서이고, 비중도 ±4%p 안이다. 설명이 모델 종류에 흔들리지 않는다는 확인이다.
3. **나머지 3개 변수 비중은 Boosting이 더 크다 (7% vs 3%).** 얕은 나무를 차례로 쌓는 Boosting은 앞 나무가 남긴 작은 오차를 노이즈 변수로도 맞추려 하는 것으로 보인다. 학습률을 낮추거나 조기 종료를 쓰면 줄어들 것이다(이 저장소에서는 시험하지 않았다).
4. **Random Forest를 유지한 이유**: AUC 차이가 작고, 나무를 독립적으로 만들어 설명(확률 단위 SHAP)이 직관적이며, 명세가 Random Forest를 예로 든다.


## 요구 사항별 위치

명세의 최종 결과물·기능 요구 사항·과제 목표마다 확인할 곳을 정리했다.

| 요구 사항 (명세) | 확인할 곳 |
|---|---|
| `finance_data.csv`를 그대로 사용, 타겟 제외 | [`src/data_gen.py`](src/data_gen.py), [`logs/analysis_clustering.log`](logs/analysis_clustering.log) [1], [데이터 준비](#데이터-준비) |
| K-Means 전 스케일링 | `src/analysis_clustering.py`의 `StandardScaler`, 로그 [1] |
| Elbow + Silhouette로 K 선정 | [`figures/cluster_k_selection.png`](figures/cluster_k_selection.png), [최적 K 선정](#최적-k-선정) |
| PCA 2차원 산점도 + Explained Variance | [`figures/cluster_pca_scatter.png`](figures/cluster_pca_scatter.png), [`figures/pca_explained_variance.png`](figures/pca_explained_variance.png) |
| 군집 특징과 페르소나 | [군집 요약](#군집-요약), [페르소나 정의](#페르소나-정의), [`figures/cluster_profile_heatmap.png`](figures/cluster_profile_heatmap.png) |
| Tree 모델 + TreeExplainer | `src/analysis_shap.py`의 `train_model()`, `shap.TreeExplainer` |
| Summary Plot PNG | [`figures/shap_summary.png`](figures/shap_summary.png), [Global SHAP 해석](#global-shap-해석) |
| Local 승인/거절 Waterfall·Force | [`figures/shap_waterfall_reject.png`](figures/shap_waterfall_reject.png), [`figures/shap_waterfall_approve.png`](figures/shap_waterfall_approve.png), [`figures/force_reject.html`](figures/force_reject.html), [Local 사례 2건](#local-사례-2건) |
| Dependence Plot PNG + 인사이트 2문장 이상 | `figures/shap_dependence_*.png` 3장, [Dependence Plot 인사이트](#dependence-plot-인사이트) |
| 그래프의 비즈니스 해석, 군집별 전략 | 그림마다 붙인 해석, [실행 제언](#실행-제언) |
| `requirements.txt`에 shap/scikit-learn 버전 | [`requirements.txt`](requirements.txt) |
| 실행 순서 clustering → shap → README | [실행 방법](#실행-방법) |
| (과제 목표) 거리 기반 군집 원리 | [STUDY 1단계](STUDY.md#1단계-거리와-스케일링), [STUDY 2단계](STUDY.md#2단계-k-means-군집화) |
| (과제 목표) PC와 원래 변수의 차이 | [군집 요약](#군집-요약)의 PCA 그림 읽기, [`figures/pca_loadings.png`](figures/pca_loadings.png), [STUDY 4단계](STUDY.md#4단계-pca와-설명된-분산) |
| (추가 분석) Feature Importance와 SHAP의 차이 | [트리 기본 중요도와 SHAP 비교](#트리-기본-중요도와-shap-비교), [`figures/importance_compare.png`](figures/importance_compare.png), 로그 [9] |
| (추가 분석) 분포 변화 시 운영 대응 | [운영 모니터링과 재학습](#운영-모니터링과-재학습), [`src/monitoring.py`](src/monitoring.py), [`logs/monitoring.log`](logs/monitoring.log) |
| (과제 목표) Global과 Local의 차이 | [STUDY 8단계](STUDY.md#8단계-shap-그림-읽기--summary-waterfall-force-dependence) |
| (과제 목표) 비기술자 전달 | [Local 사례 2건](#local-사례-2건)의 "고객에게 하는 설명", [STUDY 10단계](STUDY.md#10단계-결과를-비기술자에게-전하기) |
| (보너스) 대시보드, 알고리즘 비교 | [보너스 과제](#보너스-과제) |

## 할 일

명세의 기능 요구 사항이다.

### 1. 데이터 준비

- [x] Mission 23에서 생성한 `finance_data.csv` 파일을 그대로 사용한다. (명세 코드 그대로 `src/data_gen.py`)
- [x] 군집화 분석 시에는 타겟 변수(`credit_score`, `is_overdue`)를 제외하고 입력 변수만 사용한다.
- [x] 전처리는 허용 범위에서만 한다. (스케일링만. 결측치 0개, 이상치는 확인 후 유지)

### 2. 고객 군집화

- [x] K-Means 적용 전에 데이터 스케일링을 수행한다.
- [x] Elbow Method와 Silhouette Score를 통해 최적의 K를 선정한다.
- [x] K 결정 가이드(Silhouette 우선, Elbow 보조, 해석 가능성)를 따른다.
- [x] PCA를 적용하여 군집 결과를 2차원 산점도로 시각화한다.
- [x] PCA 시각화에 Explained Variance Ratio를 표시한다.
- [x] 각 군집의 통계적 특징과 페르소나를 정의한다.

### 3. 모델 해석 (XAI)

- [x] Tree 기반 모델(Random Forest)에 shap 라이브러리를 적용한다.
- [x] TreeExplainer를 사용한다. (분석·그림은 모두 TreeExplainer. KernelExplainer는 비교 장에서 속도·값 확인용으로만 돌림)
- [x] Summary Plot을 PNG로 저장한다.
- [x] 승인 1건, 거절 1건을 선정 기준에 따라 고른다(군집 대표 고객).
- [x] Waterfall Plot PNG와 Force Plot HTML·PNG로 저장한다.
- [x] Dependence Plot을 PNG로 저장한다(3개).
- [x] 변수 선택 기준(상위 2개 + 비즈니스 변수 1개)을 따른다.
- [x] Dependence Plot 인사이트를 2문장 이상 쓴다(변수마다 3문장).

### 4. 인사이트 리포트

- [x] 그래프의 비즈니스적 의미를 텍스트로 기술한다.
- [x] 군집별 마케팅/리스크 관리 전략 제언을 포함한다.
- [x] 권장 섹션 구조를 따른다.

### 5. 제출 준비

- [x] shap/scikit-learn 버전을 `requirements.txt`에 명시한다.
- [x] 실행 순서대로 파일을 구성한다.

### 보너스

- [x] `src/app.py` Streamlit 대시보드
- [x] DBSCAN과 Hierarchical Clustering을 적용하고 K-Means와 비교

## 데이터셋

| 항목 | 내용 |
|---|---|
| 이름 | `finance_data.csv` (가상의 금융 고객 데이터) |
| 출처 | 과제 명세 "[참고 사항] 데이터셋 확보 가이드"의 생성 코드 → [`src/data_gen.py`](src/data_gen.py) |
| 라이선스 | 명세 코드로 만든 합성 데이터라 외부 라이선스가 없다. 실제 개인 정보가 없다 |
| 규모 | 10,000행, 8컬럼 (입력 6개 + 타겟 2개), 결측치 0개 |
| 연체 비율 | 12.01% (1,201명) |
| 저장 위치 | 저장소 맨 위 폴더 (명세 코드가 실행한 폴더에 저장함). `*.csv`는 `.gitignore`로 제외 |

| 변수 | 생성 방법 (명세 코드) | 연체와의 관계 |
|---|---|---|
| `age` | 20\~69 균등 | 없음 |
| `annual_income` | 정규분포(5000, 2000), 1500 미만은 1500 | 신용 점수 +0.03/만원 |
| `spending_score` | 1\~99 균등 | 없음 |
| `debt_ratio` | 0\~1 균등 | 신용 점수 −100 × 비율 |
| `credit_card_count` | 1\~9 균등 | 없음 |
| `overdue_count_6m` | 포아송(0.5) | 신용 점수 −50/회 |
| `credit_score` (타겟) | 300 + 위 세 항목 + 잡음 N(0, 30) | |
| `is_overdue` (타겟) | 신용 점수 하위 15% 중 약 80% | |

과제 밖에서 SHAP을 따로 연습할 때 쓸 수 있는 공개 신용 데이터: [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (둘 다 UCI, CC BY 4.0). 명세가 외부 데이터 병합을 금지하므로 이 저장소에는 쓰지 않았다.

## 명세에서 확인할 점

명세가 모호하거나 이 저장소가 해석해서 정한 곳이다.

| 모호한 점 | 이 저장소의 선택 |
|---|---|
| **분류 모델의 출처**: "Mission 23에서 학습한 분류 모델"을 입력으로 하라고 한다. 다른 저장소의 모델 파일을 가져오면 이 저장소만으로는 재현할 수 없다 | **재현성을 위해 모델을 이 저장소 안에서 다시 학습했다.** 같은 데이터(명세 코드 그대로)와 같은 방식(Random Forest, class_weight, GridSearchCV)으로 이 저장소 안에서 다시 학습해, A5-2만으로 처음부터 재현되게 했다. A5-1 모델로 바꾸려면 `artifacts/model.joblib`의 `model`만 바꾸면 된다 |
| **분류 모델의 입력 변수**: 타겟 제외는 "군집화 분석 시에는"이라고만 적혀 있다 | `credit_score`도 **뺐다**. `is_overdue`가 `credit_score`로 만들어져, 넣으면 SHAP의 70.6%를 차지하는 순환 설명이 된다. 넣었을 때의 결과(AUC 0.9845)는 로그 [8]에 비교로 남겼다 |
| **거절 기준 숫자**: "예측 확률이5 이상"에서 숫자가 깨져 있다 | 확률이므로 **0.5**로 읽었다(`THRESHOLD = 0.5`) |
| **승인 케이스 문구**: "연체(is_overdue=0) 예측 확률이 높은 고객" | "연체하지 않을 확률이 높은 고객", 즉 연체 예측 확률이 0.5 미만이고 낮은 고객으로 읽었다. 고른 고객의 연체 확률은 1.0% |
| **K 선정에서 Silhouette 최대(K=10)를 고르지 않음** | 가이드가 "최종적으로 해석 가능성을 고려"하라고 했고, K끼리 Silhouette 차이(최대 0.009)가 seed 흔들림 수준이라 K=4를 골랐다([근거](#최적-k-선정)) |
| **Dependence Plot 개수**: 결과물은 "1개 이상", 선택 기준은 "상위 1\~2개 + 비즈니스 1개" | 선택 기준을 따라 3개 |
| **버전 명시 파일**: "shap/scikit-learn 버전을txt에 명시"에서 파일 이름이 잘려 있다 | `requirements.txt`로 읽었다. `uv export`로 만들고 맨 위에 실행 확인 버전을 주석으로 적었다 |
| **보너스 1의 "이탈 확률"**: 이 데이터의 분류 타겟은 연체 여부다 | **연체 예측 확률**로 읽었다 |
| **Streamlit 허용 여부**: 허용 라이브러리 표에는 없지만 보너스 1이 Streamlit을 명시한다 | 보너스 1에만 쓴다(`src/app.py`, `src/check_app.py`). 필수 분석 스크립트는 Streamlit 없이 돈다 |
| **노트북 vs 스크립트** | 둘 다 허용. 스크립트로 만들었다(`src/analysis_clustering.py`, `src/analysis_shap.py`). 결과는 `logs/`와 `figures/`에 남는다 |
| **데이터 저장 위치**: 이전 과제 관례는 `data/`, 명세 코드는 실행 폴더에 저장 | 명세 코드를 바꾸지 않으려고 맨 위 폴더에 둔다. `*.csv`는 git에서 제외 |
| **SHAP 단위**: 명세 예시는 "연체 횟수(+0.35)"처럼 단위를 말하지 않는다 | `predict_proba` **확률 단위**로 계산했다(Random Forest TreeExplainer의 기본). "+0.34 = 연체 확률 34%p 올림"으로 비기술자에게 바로 말할 수 있다 |

## 참고 자료

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
- S. P. Lloyd, [Least squares quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489), IEEE Trans. Information Theory 28(2), 129–137, 1982 — K-Means (Lloyd 알고리즘)
- J. MacQueen, [Some methods for classification and analysis of multivariate observations](https://projecteuclid.org/euclid.bsmsp/1200512992), 5th Berkeley Symposium, 281–297, 1967 — "k-means"라는 이름
- K. Pearson, [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720), Philosophical Magazine 2(11), 559–572, 1901 — PCA
- H. Hotelling, Analysis of a complex of statistical variables into principal components, J. Educational Psychology 24, 417–441, 1933 — PCA ("주성분")
- L. Breiman, [Random Forests](https://doi.org/10.1023/A:1010933404324), Machine Learning 45, 5–32, 2001 ([저자 공개본](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf), 절 번호는 이 판 기준) — Random Forest
- J. H. Ward Jr., [Hierarchical Grouping to Optimize an Objective Function](https://doi.org/10.1080/01621459.1963.10500845), JASA 58(301), 236–244, 1963 — Hierarchical (Ward)
- S. M. Lundberg, S.-I. Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874), NeurIPS 2017 — SHAP
- S. M. Lundberg 외, [From local explanations to global understanding with explainable AI for trees](https://www.nature.com/articles/s42256-019-0138-9), Nature Machine Intelligence 2020 — TreeExplainer
- [SHAP 문서](https://shap.readthedocs.io/)
- P. J. Rousseeuw, [Silhouettes: a graphical aid to the interpretation and validation of cluster analysis](https://doi.org/10.1016/0377-0427(87)90125-7), J. Comput. Appl. Math. 1987
- M. Ester 외, [A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf), KDD 1996 — DBSCAN
- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html), [Decomposition (PCA)](https://scikit-learn.org/stable/modules/decomposition.html#pca)

아래는 비교·설명에 쓴 방법의 "원 논문에서" 칸, 두 계보, 후속 방법에서 인용하거나 소개한 문헌이다.

- D. Arthur, S. Vassilvitskii, [k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf), SODA 2007 — k-means++ 시작점
- C. Elkan, [Using the Triangle Inequality to Accelerate k-Means](https://cdn.aaai.org/ICML/2003/ICML03-022.pdf), ICML 2003 — Elkan 가속
- L. Breiman, J. Friedman, R. Olshen, C. Stone, Classification and Regression Trees (CART), 1984 — 결정 나무, 불순도 중요도 (원문 확인 못 함)
- J. H. Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451), Annals of Statistics 29(5), 1189–1232, 2001 — 부분 의존 그림(§8.2), Gradient Boosting
- C. Strobl, A.-L. Boulesteix, A. Zeileis, T. Hothorn, [Bias in random forest variable importance measures](https://doi.org/10.1186/1471-2105-8-25), BMC Bioinformatics 8:25, 2007 — MDI 편향 (초록 확인)
- A. Fisher, C. Rudin, F. Dominici, [All Models are Wrong, but Many are Useful](http://www.jmlr.org/papers/v20/18-760.html), JMLR 20, 2019 — Model Class Reliance
- L. S. Shapley, A value for n-person games, Contributions to the Theory of Games 2, 307–317, 1953 — Shapley 값 (원문 확인 못 함)
- S. Lipovetsky, M. Conklin, Analysis of regression in game theory approach, Applied Stochastic Models in Business and Industry 17(4), 2001 — Shapley regression (원문 확인 못 함)
- E. Štrumbelj, I. Kononenko, Explaining prediction models and individual predictions with feature contributions, Knowledge and Information Systems 41(3), 2014 — Shapley sampling (원문 확인 못 함)
- M. T. Ribeiro, S. Singh, C. Guestrin, ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938), KDD 2016 — LIME
- S. Bach 외, On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation, PLoS One 10(7), 2015 — LRP (원문 확인 못 함)
- A. Shrikumar, P. Greenside, A. Kundaje, [Learning Important Features Through Propagating Activation Differences](https://arxiv.org/abs/1704.02685), 2017 — DeepLIFT (원문 확인 못 함)
- M. Sundararajan, A. Taly, Q. Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365), ICML 2017 — Integrated Gradients
- S. Wachter, B. Mittelstadt, C. Russell, [Counterfactual Explanations without Opening the Black Box](https://arxiv.org/abs/1711.00399), 2017 — 반사실 설명
- B. Ustun, A. Spangher, Y. Liu, [Actionable Recourse in Linear Classification](https://arxiv.org/abs/1809.06514), FAT* 2019 — 행동 제안
- D. Janzing, L. Minorics, P. Blöbaum, [Feature relevance quantification in explainable AI: A causal problem](https://arxiv.org/abs/1910.13413), arXiv 2019 — 빠진 변수를 채우는 방식
- H. Chen, J. D. Janizek, S. Lundberg, S.-I. Lee, [True to the Model or True to the Data?](https://arxiv.org/abs/2006.16234), 2020 — path(관측)와 interventional의 선택
- T. Heskes, E. Sijben, I. G. Bucur, T. Claassen, [Causal Shapley Values](https://arxiv.org/abs/2011.01625), NeurIPS 2020 — 인과 Shapley 값
- A. Y. Ng, M. I. Jordan, Y. Weiss, [On Spectral Clustering: Analysis and an algorithm](https://proceedings.neurips.cc/paper_files/paper/2001/file/801272ee79cfde7fa5960571fee36b9b-Paper.pdf), NIPS 2001 — 스펙트럴 군집
- J. Xie, R. Girshick, A. Farhadi, [Unsupervised Deep Embedding for Clustering Analysis](https://arxiv.org/abs/1511.06335), ICML 2016 — DEC

### 원문 확인 표

원문 PDF를 내려받아 텍스트를 뽑은 뒤, 본문의 "원 논문에서" 칸에 옮긴 인용문이 원문에 있는지 직접 확인했다(줄바꿈 하이픈만 정리). 원문을 구하지 못한 논문은 인용 없이 서지와 요약만 적고 "못 함"으로 표시했다. "본문" 링크를 누르면 그 논문을 붙인 절로 간다.

| 방법 | 이 저장소의 코드 | 원 논문 | 원문 확인 |
|---|---|---|---|
| K-Means (배정·이동 반복) | `KMeans(algorithm="lloyd")`, [`src/simple_kmeans.py`](src/simple_kmeans.py) | Lloyd 1982 | 확인 ([본문](#원-논문에서-lloyd-1982-least-squares-quantization-in-pcm)) |
| "k-means"라는 이름 | | MacQueen 1967 | 못 함 |
| k-means++ 시작점 | `KMeans(init="k-means++")` (sklearn 기본) | Arthur & Vassilvitskii 2007 | 확인 ([본문](#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)) |
| Elkan 가속 | [`src/framework_compare.py`](src/framework_compare.py) `algorithm="elkan"` | Elkan 2003 | 확인 ([본문](#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)) |
| PCA | `PCA` | Pearson 1901 | 확인 ([본문](#원-논문에서-pearson-1901-on-lines-and-planes-of-closest-fit-to-systems-of-points-in-space)) |
| PCA ("주성분"이라는 이름) | | Hotelling 1933 | 못 함 |
| Random Forest | `RandomForestClassifier` | Breiman 2001 | 확인 ([본문](#원-논문에서-breiman-2001-random-forests)) |
| 트리 기본 중요도 (MDI) | `model.feature_importances_` ([로그](logs/analysis_shap.log) [9]) | CART (Breiman 외 1984)의 불순도 감소 | 못 함 (Friedman 2001 §8.1이 출처로 인용하는 것만 확인) |
| MDI의 편향 | 같은 곳 | Strobl 외 2007 | 초록 확인 ([본문](#원-논문에서-breiman-2001-10절-strobl-외-2007)) |
| Permutation Importance | `permutation_importance` ([로그](logs/analysis_shap.log) [9]) | Breiman 2001 §10 | 확인 ([본문](#원-논문에서-breiman-2001-10절-strobl-외-2007)) |
| Dependence Plot의 뿌리 (부분 의존) | `shap.dependence_plot` | Friedman 2001 §8.2 | 확인 ([본문](#원-논문에서-friedman-2001-부분-의존-그림)) |
| Shapley 값 | [`src/shap_bruteforce.py`](src/shap_bruteforce.py) | Shapley 1953 | 못 함 (SHAP 2017 참고문헌 [6]으로 서지만 확인) |
| SHAP, Kernel SHAP | `shap.TreeExplainer`, `shap.KernelExplainer` ([`src/framework_compare.py`](src/framework_compare.py)) | Lundberg & Lee 2017 | 확인 ([본문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)) |
| Tree SHAP (path / interventional) | `shap.TreeExplainer(model)`, `feature_perturbation="interventional"` | Lundberg 외 2020 | 확인 ([본문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)) |
| path와 interventional 중 무엇을 고르나 | [SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)의 결과 2 | Chen 외 2020, Janzing 외 2019 | 확인 ([본문](#원-논문에서-chen-외-2020-janzing-외-2019)) |
| LIME (비교만, 실행 안 함) | | Ribeiro 외 2016 | 확인 ([본문](#shap-바로-앞의-방법-lime-ribeiro-외-2016과-kernel-shap)) |
| 반사실 설명, 행동 제안 (비교만) | | Wachter 외 2017, Ustun 외 2019 | 확인 ([본문](#원-논문에서-wachter-외-2017-ustun-외-2019)) |
| DBSCAN | `DBSCAN` | Ester 외 1996 | 확인 ([본문](#원-논문에서-ester-외-1996-dbscan)) |
| Ward 연결 | `AgglomerativeClustering(linkage="ward")` | Ward 1963 | 못 함 |
| Silhouette | `silhouette_score` | Rousseeuw 1987 | 못 함 |
