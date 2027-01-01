# 명세 대조

명세의 기준마다 결과가 무엇이고 어디에 있는지, 문구가 모호한 곳을 어떻게 읽었는지 알 수 있다.

[← 이전: 실제 프레임워크와 비교](05_frameworks.md) · [README](../README.md) · [다음: 복습과 참고 자료 →](07_review_and_papers.md)

## 목차

- [명세 기준별 결과](#명세-기준별-결과)
- [할 일](#할-일)
  - [1. 데이터 준비](#1-데이터-준비)
  - [2. 고객 군집화](#2-고객-군집화)
  - [3. 모델 해석 (XAI)](#3-모델-해석-xai)
  - [4. 인사이트 리포트](#4-인사이트-리포트)
  - [5. 제출 준비](#5-제출-준비)
  - [보너스](#보너스)
- [명세에서 확인할 점](#명세에서-확인할-점)

## 명세 기준별 결과

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 데이터 | Mission 23의 `finance_data.csv` 그대로 | 명세 코드 그대로 [`src/data_gen.py`](../src/data_gen.py) 실행: 10,000행, 연체율 12.01% ([로그](../logs/data_gen.log)) | ✅ |
| 군집화 입력 변수 | 타겟(신용 점수, 연체 여부) 제외 | 입력 변수 6개만 사용. 타겟은 K-Means에 넣지 않았고, 군집을 만든 뒤 위험도를 보고 K를 견주는 데만 사용 | ✅ |
| 스케일링 | K-Means 전에 수행 | StandardScaler (모든 변수 평균 0, 표준편차 1) | ✅ |
| 최적 K | Silhouette 우선, Elbow 보조, 해석 가능성 고려 | K = 2\~10 비교. Silhouette 0.124\~0.138로 차이 작음, Elbow 꺾임 없음 → 해석 가능성으로 **K = 4** ([근거](03_insight_report.md#최적-k-선정)) | ✅ |
| PCA 시각화 | 2차원 산점도, 군집별 색, Explained Variance 표시 | PC1 17.5% + PC2 17.1% = **34.6%** 를 축 이름과 제목에 표시 ([그림](../figures/cluster_pca_scatter.png)) | ✅ |
| 군집 특징·페르소나 | 각 군집의 통계적 특징과 페르소나 | [군집 요약](03_insight_report.md#군집-요약) 표, [페르소나 정의](03_insight_report.md#페르소나-정의) 4개 | ✅ |
| Tree 모델 + SHAP | TreeExplainer 우선 | Random Forest + `shap.TreeExplainer` (KernelExplainer는 [비교](05_frameworks.md#비교-방법)에서 속도·값 확인용으로만 씀) | ✅ |
| Summary Plot | PNG 저장 | [`figures/shap_summary.png`](../figures/shap_summary.png), [`figures/shap_importance_bar.png`](../figures/shap_importance_bar.png) | ✅ |
| Local 사례 | 승인·거절 각 1건, Waterfall PNG 또는 Force HTML | 거절 #861 (64.9%), 승인 #6163 (1.0%). Waterfall PNG + Force HTML·PNG 모두 저장 | ✅ |
| Dependence Plot | 1개 이상 PNG, 인사이트 2문장 이상 | 상위 2개(연소득, 연체 횟수) + 비즈니스 변수(부채 비율) = **3개**, 변수마다 인사이트 3문장 | ✅ |
| SHAP 샘플링 (권장) | 1,000\~2,000건 | 테스트 세트 2,000명 전부 | ✅ |
| 중요도 방법 비교 | (추가 분석) | 같은 모델에 MDI·Permutation·SHAP을 계산해 비교. 노이즈 변수 3개 비중 MDI 5.0% vs Permutation 0.2% vs SHAP 3.2% ([비교](03_insight_report.md#트리-기본-중요도와-shap-비교)) | ✅ |
| 운영 대응 | (추가 분석) | 드리프트 시나리오 4개로 PSI·거절 비율·AUC·SHAP 비중 경보를 시험하고 재학습 효과 확인 ([운영 모니터링](04_operations_and_bonus.md#운영-모니터링과-재학습)) | ✅ |
| 리포트 | 그래프의 비즈니스 해석, 군집별 전략 | [인사이트 리포트](03_insight_report.md#인사이트-리포트-전체), [실행 제언](03_insight_report.md#실행-제언) | ✅ |
| 라이브러리 버전 | shap/scikit-learn 버전을 `requirements.txt`에 | shap 0.54.1, scikit-learn 1.9.1 ([`requirements.txt`](../requirements.txt) 첫 줄과 본문) | ✅ |
| (보너스 1) 대시보드 | `src/app.py`, 입력 → 확률 + SHAP 설명 | Streamlit [`src/app.py`](../src/app.py), 점검 [로그](../logs/check_app.log) | ✅ |
| (보너스 2) 알고리즘 비교 | DBSCAN 또는 Hierarchical | 둘 다 적용, K-Means와 ARI·Silhouette 비교 ([보너스 2](04_operations_and_bonus.md#보너스-2-군집화-알고리즘-비교)) | ✅ |

**결과가 명세 예시와 다른 점**: 명세 예시는 Silhouette 0.42, PCA 두 축 73%다. 이 데이터에서는 Silhouette 0.13, PCA 두 축 34.6%가 나왔다. 계산이 틀린 것이 아니라, 데이터 생성 코드가 6개 변수를 **서로 독립적으로** 무작위 생성했기 때문이다(변수끼리 상관 최대 0.031). 원래 뭉쳐 있는 고객 무리가 없고, 정보가 6개 방향에 고르게 퍼져 있다. 자세한 분석은 [한계와 추가 실험](03_insight_report.md#한계와-추가-실험)에 있다.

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

## 명세에서 확인할 점

명세가 모호하거나 이 저장소가 해석해서 정한 곳이다.

| 모호한 점 | 이 저장소의 선택 |
|---|---|
| **분류 모델의 출처**: "Mission 23에서 학습한 분류 모델"을 입력으로 하라고 한다. 다른 저장소의 모델 파일을 가져오면 이 저장소만으로는 재현할 수 없다 | **재현성을 위해 모델을 이 저장소 안에서 다시 학습했다.** 같은 데이터(명세 코드 그대로)와 같은 방식(Random Forest, class_weight, GridSearchCV)으로 이 저장소 안에서 다시 학습해, A5-2만으로 처음부터 재현되게 했다. A5-1의 모델은 전처리와 나무가 한 Pipeline으로 묶여 있어 그대로는 `TreeExplainer`에 넣을 수 없다. 바꾸려면 Pipeline에서 전처리와 나무 모델을 나누고, `src/steps/analysis_shap.py`의 학습 부분을 불러오기로 고쳐야 한다 |
| **분류 모델의 입력 변수**: 타겟 제외는 "군집화 분석 시에는"이라고만 적혀 있다 | `credit_score`도 **뺐다**. `is_overdue`가 `credit_score`로 만들어져, 넣으면 SHAP의 70.6%를 차지하는 순환 설명이 된다. 넣었을 때의 결과(AUC 0.9845)는 로그 [8]에 비교로 남겼다 |
| **거절 기준 숫자**: "예측 확률이5 이상"에서 숫자가 깨져 있다 | 확률이므로 **0.5**로 읽었다(`THRESHOLD = 0.5`) |
| **승인 케이스 문구**: "연체(is_overdue=0) 예측 확률이 높은 고객" | "연체하지 않을 확률이 높은 고객", 즉 연체 예측 확률이 0.5 미만이고 낮은 고객으로 읽었다. 고른 고객의 연체 확률은 1.0% |
| **K 선정에서 Silhouette 최대(K=10)를 고르지 않음** | 가이드가 "최종적으로 해석 가능성을 고려"하라고 했고, K=10과 K=4의 Silhouette 차이가 0.009로 작고 모든 K가 0.25 미만이라 해석하기 좋은 K=4를 골랐다([근거](03_insight_report.md#최적-k-선정)) |
| **Dependence Plot 개수**: 결과물은 "1개 이상", 선택 기준은 "상위 1\~2개 + 비즈니스 1개" | 선택 기준을 따라 3개 |
| **버전 명시 파일**: "shap/scikit-learn 버전을txt에 명시"에서 파일 이름이 잘려 있다 | `requirements.txt`로 읽었다. `uv export`로 만들고 맨 위에 실행 확인 버전을 주석으로 적었다 |
| **보너스 1의 "이탈 확률"**: 이 데이터의 분류 타겟은 연체 여부다 | **연체 예측 확률**로 읽었다 |
| **Streamlit 허용 여부**: 허용 라이브러리 표에는 없지만 보너스 1이 Streamlit을 명시한다 | 보너스 1에만 쓴다(`src/app.py`, `src/experiments/check_app.py`). 필수 분석 스크립트는 Streamlit 없이 돈다 |
| **노트북 vs 스크립트** | 둘 다 허용. 스크립트로 만들었다(`src/steps/analysis_clustering.py`, `src/steps/analysis_shap.py`). 결과는 `logs/`와 `figures/`에 남는다 |
| **데이터 저장 위치**: 이전 과제 관례는 `data/`, 명세 코드는 실행 폴더에 저장 | 명세 코드를 바꾸지 않으려고 맨 위 폴더에 둔다. `*.csv`는 git에서 제외 |
| **SHAP 단위**: 명세 예시는 "연체 횟수(+0.35)"처럼 단위를 말하지 않는다 | `predict_proba` **확률 단위**로 계산했다(Random Forest TreeExplainer의 기본). "+0.34 = 연체 확률 34%p 올림"으로 비기술자에게 바로 말할 수 있다 |

---

[← 이전: 실제 프레임워크와 비교](05_frameworks.md) · [README](../README.md) · [다음: 복습과 참고 자료 →](07_review_and_papers.md)
