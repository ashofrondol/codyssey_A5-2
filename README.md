# A5-2 : AI가 왜 그런 결정을 했는지 이유를 사람에게 설명해주게 하기

> 분야: 머신러닝 · 학습시간: 80시간 · 필수
>
> 발표 슬라이드: [docs/presentation.html](docs/presentation.html) (브라우저로 열기, ← → 이동, N 발표자 노트) · 원리와 자세한 풀이: [공부용 문서](#공부용-문서)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [문제와 명세의 제약](#문제와-명세의-제약)
- [데이터 상태](#데이터-상태)
- [문제 해결 과정](#문제-해결-과정)
- [결과: 고객은 누구인가 (군집과 페르소나)](#결과-고객은-누구인가-군집과-페르소나)
- [결과: 모델은 무엇을 보고 판정했나 (Global SHAP)](#결과-모델은-무엇을-보고-판정했나-global-shap)
- [결과: 이 고객은 왜 거절·승인됐나 (Local 사례 2건)](#결과-이-고객은-왜-거절승인됐나-local-사례-2건)
- [실행 제언](#실행-제언)
- [한계](#한계)
- [공부용 문서](#공부용-문서)
- [요구 사항별 위치](#요구-사항별-위치)
- [파일 구조](#파일-구조)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)

## 프로젝트 개요

금융 고객 데이터(`finance_data.csv`, 10,000명)로 **"AI가 왜 이 고객의 대출을 거절했는가?"** 를 사람이 읽을 수 있게 설명하는 분석 파이프라인을 만들었다.

**핵심 결과**: 고객을 페르소나 4개로 나누고, 테스트 AUC 0.942인 모델의 판정을 변수별 몫으로 쪼갰다. 판정은 주로 연소득, 6개월 연체 횟수, 부채 비율로 정해졌다. 자세한 숫자는 [Global SHAP 결과](#결과-모델은-무엇을-보고-판정했나-global-shap)에 있다.

이 문서에는 과제를 풀어 간 **과정**과 분석 결론만 담았다. 명세가 요구한 것 → 데이터의 상태 → 해결 방법을 정한 과정 → 결과와 해석 → 실행 제언과 한계 순서다. 모델의 동작 원리, 전체 리포트, 원 논문 풀이는 [공부용 문서](#공부용-문서)로 나눠 두었다.

## 문제와 명세의 제약

은행 AI가 대출을 거절하면 금융 당국과 고객은 "왜?"라고 묻는다. 명세는 이 질문에 답하는 길을 세 단계로 정했다. 세 단계를 하나의 분석으로 이었다.

| 단계 | 질문 | 방법 | 결과물 |
|---|---|---|---|
| 1. 군집화 | 우리 고객은 **누구인가**? | StandardScaler → K-Means → PCA 2차원 시각화 | [`src/steps/analysis_clustering.py`](src/steps/analysis_clustering.py), 군집별 페르소나 |
| 2. 분류 | 대출을 **줄까 말까**? | Random Forest (class_weight, GridSearchCV) | [`src/steps/analysis_shap.py`](src/steps/analysis_shap.py) 앞부분, 연체 예측 모델 |
| 3. 설명 | **왜** 그렇게 판정했나? | SHAP TreeExplainer: Summary, Waterfall/Force, Dependence | [`src/steps/analysis_shap.py`](src/steps/analysis_shap.py) 뒷부분, `figures/shap_*.png` |
| 연결 | 페르소나마다 판정 이유는? | 군집 중심에 가장 가까운 고객을 대표로 골라 Local SHAP | [페르소나와 SHAP 잇기](docs/03_insight_report.md#페르소나와-shap-잇기) |

명세가 이미 정한 것과 직접 정해야 하는 것을 먼저 나눴다. 가운데 칸은 지키면 되고, 오른쪽 칸은 근거가 필요하다.

| 주제 | 명세가 정한 것 | 직접 정해야 한 것 |
|---|---|---|
| 데이터 | Mission 23 데이터 그대로. 컬럼 추가·외부 데이터·증강 금지, 이상치 제거는 허용 | 이상치를 지울지 |
| 군집화 | 타겟을 뺀 입력으로 K-Means, 그 전에 스케일링 | 군집 결과를 어디까지 믿을지 |
| K | Silhouette 우선, Elbow 보조, 마지막에 해석 가능성 | 지표가 답을 주지 않을 때 K를 몇으로 할지 |
| 분류 모델 | Mission 23(A5-1)에서 학습한 모델(Random Forest 등), Tree 기반, scikit-learn 내장 모델만 (XGBoost, LightGBM 금지) | A5-1의 모델을 가져올지 다시 학습할지, 어떤 입력과 설정을 쓸지 |
| 설명 | SHAP, TreeExplainer 우선, 1,000\~2,000건 권장 | 계산된 설명이 맞는지 어떻게 확인할지 |
| 사례 | 승인·거절 각 1건, 군집 대표 고객 권장 | 누구를 대표로 고를지 |

명세의 문구가 모호해 해석이 필요했던 곳은 [명세에서 확인할 점](docs/06_spec.md#명세에서-확인할-점)에 따로 모았다.

## 데이터 상태

해결 방법을 정하기 전에 데이터부터 살폈다. 각 특징이 어떤 결정으로 이어졌는지는 바로 뒤 [문제 해결 과정](#문제-해결-과정)에 있다.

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

**결정의 근거가 된 특징** (단위와 이상치는 [로그](logs/analysis_clustering.log) [1], 상관은 [6], 정답의 재료는 [`src/data_gen.py`](src/data_gen.py))

| 특징 | 값 |
|---|---|
| 변수의 단위 | 표준편차가 연소득 1,934, 부채 비율 0.29로 크게 다르다 |
| 이상치 (IQR 규칙) | 연소득 40개, 연체 횟수 150개(3\~4회). 잘못된 값이 아니라 생성 규칙에서 나온 값이다 |
| 변수끼리의 상관 | 생성 코드가 변수를 따로따로 뽑아 서로 거의 독립이다. 군집을 만든 뒤에 잰 상관은 최대 0.031 |
| 정답의 재료 | `is_overdue`는 `credit_score`로 만들어진다 |

## 문제 해결 과정

직접 정해야 했던 여섯 가지를 분석 순서대로 적었다. 항목마다 **본 것**(명세, 데이터, 또는 먼저 돌려 본 실험) → **선택지** → **정한 것** → **확인한 결과**로 썼다. 결정 2와 3의 Silhouette은 K-Means를 K = 2\~10으로 먼저 돌려 본 뒤에 안 것이다.

### 결정 1. 군집화 전에 데이터를 어떻게 손볼까

- **본 것**: K-Means는 거리를 재는데, 표준편차가 연소득 1,934와 부채 비율 0.29로 크게 다르다. IQR 규칙에 걸리는 값도 있다(연소득 40개, 연체 횟수 3\~4회 150개).
- **선택지**: 이상치를 지우기 / 남기기. 스케일링은 명세가 요구한다.
- **정한 것**: StandardScaler로 눈금을 맞추고 이상치는 **남겼다**. 연체가 많은 고객은 오류가 아니라 이 분석이 찾아야 할 사람이다.
- **확인한 결과**: 연체 2\~4회 고객 963명이 따로 한 군집이 되었고, 실제 연체율이 38.9%로 가장 높았다. 지웠다면 이 무리의 일부를 잃었을 것이다.

### 결정 2. 고객을 몇 무리로 나눌까

- **본 것**: 가장 먼저 볼 Silhouette이 K = 2\~10에서 0.124\~0.138로 거의 같다. 최댓값인 K=10이 K=4보다 0.009 높지만, 모두 0.25 미만이라 어느 K도 뚜렷한 덩어리를 보여 주지 못한다. Elbow에도 꺾이는 곳이 없다.
- **선택지**: Silhouette이 가장 높은 K=10 / 두 번째인 K=2 / 해석하기 좋은 K.
- **정한 것**: 명세의 마지막 기준인 해석 가능성으로 **K=4**를 골랐다. Silhouette만 따르면 K=10이지만, 이 작은 차이보다 무리를 한 문장으로 부를 수 있는지를 더 중요하게 봤다. K=2는 연체 유무로만 갈리고, K=3은 고위험군에 연체 1회 고객이 섞인다. K=5는 고위험군은 그대로인데 나머지가 연체와 상관없는 카드 수(약 3장과 7장)까지 섞여 다시 나뉜다.
- **확인한 결과**: 군집을 만들 때 쓰지 않은 실제 연체율이 2.9%, 11.9%, 13.8%, 38.9%로 갈렸다([최적 K 선정](docs/03_insight_report.md#최적-k-선정)).

K를 견줄 때는 군집별 실제 연체율도 함께 봤다. 그래서 이 확인은 완전히 독립된 검증이 아니라, 해석하기 좋은 K를 고른 근거의 일부다.

### 결정 3. 군집 결과를 어디까지 믿을까

- **본 것**: 생성 코드가 변수 6개를 따로따로 뽑고, Silhouette이 모두 0.25 미만이다. 뚜렷한 덩어리가 없다는 신호다.
- **선택지**: 군집을 "자연스러운 무리"라고 부르기 / 다른 방법으로도 확인하기.
- **정한 것**: 명세의 보너스 2(다른 군집법과 비교)를 이 확인에 썼다. K-Means와 기준은 같지만 하나씩 합쳐 가는 **Ward**와, 밀도로 묶어 원리가 다른 **DBSCAN**으로 다시 나눠 봤다.
- **확인한 결과**: Ward는 K-Means와 약하게만 겹쳤고(ARI 0.38), DBSCAN은 대부분을 한 덩어리로 봤다. 그래서 페르소나를 자연스러운 무리가 아니라 "**고객 공간을 나눈 구역**"으로 설명한다.

### 결정 4. 어떤 모델을, 어떤 입력으로 학습할까

- **본 것**: 명세는 scikit-learn의 트리 모델만 허용하고, 연체는 12.01%뿐이다. `is_overdue`는 `credit_score`로 만들어진다.
- **선택지**: A5-1의 모델을 가져오기 / 다시 학습하기. `credit_score`를 넣어 성능을 올리기 / 빼고 설명을 살리기.
- **정한 것**: 명세가 예로 든 Random Forest를 쓰되, 이 저장소만으로 재현되도록 같은 데이터로 다시 학습했다. `credit_score`를 **뺀** Random Forest를 `class_weight='balanced'`와 GridSearchCV로 학습했다. 이 과제의 목적은 점수를 높이는 것이 아니라 이유를 설명하는 것이기 때문이다.
- **확인한 결과**: `credit_score`를 넣으면 AUC는 0.9845로 오르지만 SHAP의 70.6%를 혼자 차지한다. "점수가 낮아서 거절"이라는 제자리 설명이 된다. 뺀 모델의 AUC는 0.942다. 부스팅과 비교해도 AUC 차이가 약 0.003이라 Random Forest를 유지했다.

### 결정 5. 설명이 맞는지 어떻게 확인할까

- **본 것**: SHAP은 라이브러리가 숫자를 내준다. 그 숫자가 틀려도 겉으로는 알 수 없다.
- **선택지**: 라이브러리를 그대로 믿기 / 다른 방법으로 검산하기.
- **정한 것**: **계산이 맞는지**와 **내용이 맞는지**를 나눠 확인했다. 계산은 덧셈 검산과 정의대로 직접 계산하기로, 내용은 데이터 생성 규칙과 다른 중요도(MDI, Permutation)에 견줘서 봤다. 중요도 비교와 직접 계산은 첫 분석을 마친 뒤에 더한 것이다.
- **확인한 결과**: 테스트 고객 2,000명 모두에서 기준값과 SHAP의 합이 예측 확률과 같았다(오차 5.0e-15 이하). 고객 2명을 직접 계산한 값과의 차이도 최대 1.7e-15였다. SHAP 상위 세 변수의 비율(47 : 30 : 23)은 생성 규칙의 비율(47 : 29 : 24)과 거의 같았고, 세 중요도 모두 상위 세 변수의 순서가 같았다.

### 결정 6. 누구의 이유를 보여 줄까

- **본 것**: 명세는 승인·거절 각 1건을 요구하고 군집 대표 고객을 권한다. 눈에 띄는 고객을 손으로 고르면 결론에 맞는 사례만 보여 주기 쉽다.
- **선택지**: 확률이 가장 극단적인 고객 / 군집의 중심에 가장 가까운 고객.
- **정한 것**: 거절은 고위험군, 승인은 저부채 안정층에서 **중심에 가장 가까운 고객**을 골랐다. 확률 0.5 이상이 거절이다.
- **확인한 결과**: 거절 #861(64.9%)은 연체 2회가 거의 유일한 이유였다. 승인 #6163(1.0%)은 연체, 부채, 소득이 고르게 위험을 낮췄다. 대표 한 명이 무리 전체와 같은지는 [군집별 평균 SHAP](docs/03_insight_report.md#페르소나와-shap-잇기)으로 따로 확인했다.

### 미리 안 것과 나중에 안 것

결과를 보고 안 것을 처음부터 안 것처럼 말하지 않으려고 나눠 적었다.

| | 내용 |
|---|---|
| **결정하기 전에** 명세와 데이터에서 안 것 | 단위 차이, 이상치의 정체, 연체 비율 12%, `credit_score`로 `is_overdue`를 만든다는 것, 생성 코드가 변수 6개를 따로따로 뽑는다는 것, 나이·소비 점수·카드 수는 연체를 만드는 규칙에 없다는 것 |
| **실험으로** 정한 것 | K=4, Random Forest의 깊이 8과 잎 10명 |
| **결과를 보고** 알게 된 것 | K-Means가 연체와 상관없는 나이로 두 군집을 갈랐다는 것과, 모델도 나이를 거의 쓰지 않았다는 것(SHAP 비중 1.0%). 비교 기준에 따라 SHAP의 부호가 바뀔 수 있다는 것(고객 #861의 연소득 −0.085와 +0.047) |

## 결과: 고객은 누구인가 (군집과 페르소나)

K=4로 나눈 네 무리다. 신용 점수와 실제 연체율은 군집을 만들 때 넣지 않고 나중에 붙였다.

| 페르소나 | 고객 수 (비율) | 특징 (전체 평균과 비교) | 실제 연체율 | 추천 액션 |
|---|---|---|---|---|
| **연체 반복 고위험군** | 963 (9.6%) | 6개월 연체 2\~4회(평균 2.17회). 소득과 부채는 평균 수준 | **38.9%** | 신규 대출·한도 상향 보류, 상환 프로그램, 6개월 무연체 시 재심사 |
| **고부채 5060 장년층** | 2,749 (27.5%) | 평균 58세, 부채 비율 0.68(전체 0.50), 소득 최저 4,805만원 | 13.8% | 대환대출, 부채 감축 상담 |
| **고부채 2030 청년층** | 2,918 (29.2%) | 평균 31세, 부채 비율 0.68, 소득 최고 5,213만원 | 11.9% | 소액·단기 상품, 부채 알림, 소득이 늘면 한도 상향 |
| **저부채 안정층** | 3,370 (33.7%) | 부채 비율 0.20, 연체 0\~1회, 소비 점수 최고 54.3 | **2.9%** | 프리미엄 카드, 한도 상향 제안 |

![PCA 산점도](figures/cluster_pca_scatter.png)

- **무리를 가른 변수는 연체 횟수, 부채 비율, 나이다.** 정답을 넣지 않았는데도 실제 연체율이 2.9%에서 38.9%까지 갈렸다. 다만 K를 고를 때 연체율도 함께 봤으므로 완전히 독립된 검증은 아니다.
- **PCA 그림에서 군집이 겹쳐 보이는 이유**: 두 축이 전체 정보의 34.6%만 담는다. 고위험군을 가른 연체 횟수는 두 축에 거의 들어가지 않는다. PC1과 PC2는 여러 변수를 섞은 축이라 "소득"이나 "위험"으로 부르지 않는다.
- **나이로 갈린 두 고부채 군집**은 위험 전략을 비슷하게 가고 상품과 채널만 나눈다. 모델은 나이를 거의 쓰지 않았다(SHAP 비중 1.0%).

K별 비교, 군집별 평균 표, 페르소나 3줄 정의는 [인사이트 리포트의 최적 K 선정](docs/03_insight_report.md#최적-k-선정)부터 이어진다.

## 결과: 모델은 무엇을 보고 판정했나 (Global SHAP)

설명할 모델은 Random Forest다. 테스트 2,000명에서 AUC 0.9422, Recall 0.8625, Precision 0.4726이다. SHAP 값은 "이 변수가 이 고객의 연체 확률을 몇 %p 올리거나 내렸나"다.

![SHAP Summary Plot](figures/shap_summary.png)

| 순위 | 변수 | 평균 \|SHAP\| | 비중 | 방향 (값과 SHAP의 상관) | 해석 |
|---|---|---|---|---|---|
| 1 | **연소득** | 0.238 | **45.2%** | −0.91 (클수록 위험 ↓) | 가장 큰 판단 기준. 소득이 낮은 고객(파랑)은 오른쪽(위험 ↑)으로 최대 +0.41, 높은 고객(빨강)은 왼쪽으로 최대 −0.56 |
| 2 | **6개월 연체 횟수** | 0.155 | **29.5%** | +0.93 (많을수록 위험 ↑) | 연체 0회(파랑)는 한 덩어리로 −0.10\~−0.30, 1회 이상(보라·빨강)은 거의 모두 0 이상(792명 중 1명만 −0.001). 0회냐 아니냐가 가장 선명하게 갈린다 |
| 3 | **부채 비율** | 0.117 | **22.1%** | +0.92 (높을수록 위험 ↑) | 소득보다 폭이 좁다(−0.31\~+0.23). 위험을 더하고 빼는 보조 기준 |
| 4\~6 | 소비 점수, 나이, 신용카드 수 | 0.008, 0.005, 0.004 | 합 3.2% | | 0 근처에 몰려 있다. 판정에 거의 안 쓰였다 |

- **갚을 능력(소득) > 갚아 온 기록(연체) > 이미 진 빚(부채)** 순으로 판정했다. 나이, 소비 성향, 카드 수로는 거의 판정하지 않는다.
- **모델이 실제 규칙을 배웠다.** 데이터 생성 규칙에서 세 변수가 신용 점수를 흔드는 크기는 47 : 29 : 24이고, SHAP 상위 세 변수의 비율은 47 : 30 : 23이다.
- **트리 기본 중요도와 다른 점**: 규칙에 없는 세 변수에 MDI는 5.0%, Permutation은 0.2%, SHAP은 3.2%를 줬다. 고객 한 명의 이유를 방향까지 말할 수 있는 것은 셋 중 SHAP뿐이다([비교](docs/03_insight_report.md#트리-기본-중요도와-shap-비교)).

### 변수 값이 바뀌면 위험이 어떻게 바뀌나 (Dependence Plot)

![연체 횟수 Dependence](figures/shap_dependence_overdue_count_6m.png)

| 변수 | 읽은 것 | 업무에서의 뜻 |
|---|---|---|
| 6개월 연체 횟수 | 0회 → 1회에서 평균 SHAP이 −0.184 → +0.066으로 25%p 뛴다. 2회가 넘으면 더 오르는 폭이 작다 | 첫 연체가 가장 중요한 경고다. 2회가 되기 전에 안내한다 |
| 연소득 ([그림](figures/shap_dependence_annual_income.png)) | 3,000\~4,000만원 근처에서 0을 지난다. 6,000만원을 넘으면 내려가는 폭이 크게 줄어든다 | 모델의 판단이 가장 크게 바뀌는 곳은 2,000만원대에서 3,000만원대로 넘어갈 때다(평균 SHAP 차이 약 20%p). 모델이 소득을 쓰는 방식일 뿐, 소득 증빙을 내면 실제 연체가 그만큼 준다는 뜻은 아니다 |
| 부채 비율 ([그림](figures/shap_dependence_debt_ratio.png)) | 0.6을 넘으면 위험을 올리는 쪽으로 돌아선다 | 고부채 군집(평균 0.68)이 바로 이 경계 위에 있다 |

구간별 숫자와 상호작용은 [Dependence Plot 인사이트](docs/03_insight_report.md#dependence-plot-인사이트)에 있다.

## 결과: 이 고객은 왜 거절·승인됐나 (Local 사례 2건)

연체 확률 0.5 이상이 거절이다. 두 고객 모두 자기 군집의 중심에 가장 가까운 대표 고객이다.

| | 거절: 고객 #861 (연체 반복 고위험군) | 승인: 고객 #6163 (저부채 안정층) |
|---|---|---|
| 입력 | 46세, 소득 4,632만원, 부채 비율 0.49, 연체 **2회** | 47세, 소득 4,920만원, 부채 비율 **0.22**, 연체 **0회** |
| 기준값 | 0.500 | 0.500 |
| 연체 횟수의 몫 | **+0.338** | **−0.181** |
| 부채 비율의 몫 | −0.096 | **−0.154** |
| 연소득의 몫 | −0.085 | **−0.150** |
| 나머지 세 변수의 합 | −0.007 | −0.006 |
| **연체 확률** | **0.649 → 거절** | **0.010 → 승인** |

![거절 케이스 Waterfall](figures/shap_waterfall_reject.png)

![승인 케이스 Waterfall](figures/shap_waterfall_approve.png)

**고객에게 하는 설명**: "소득과 부채는 문제가 없었습니다. **최근 6개월에 연체가 2번** 있었던 것이 거절의 거의 유일한 이유입니다(+33.8%p). 앞으로 6개월 동안 연체 없이 지내시면 재심사에서 결과가 달라질 수 있습니다." 이것이 군집 3 페르소나 그대로다: 소득·부채는 평균인데 연체 습관 하나가 위험을 만든다. 실제로 이 고객은 연체했다(`is_overdue=1`).

**승인 고객에게 하는 설명**: "연체 기록이 없고(−18.1%p), 부채가 소득에 비해 적어서(−15.4%p) 승인되었습니다."

Force Plot은 [거절](figures/force_reject.html)과 [승인](figures/force_approve.html) HTML로 저장했다. 기준값이 실제 연체율 12%가 아니라 0.5인 이유와 나머지 두 페르소나의 대표 고객은 [Local 사례 2건](docs/03_insight_report.md#local-사례-2건)에 있다.

## 실행 제언

| 대상 | 메시지 | 액션 | 근거 |
|---|---|---|---|
| **연체 반복 고위험군** (9.6%) | "연체를 멈추면 한도가 돌아옵니다" | 신규 대출·한도 상향 보류, 연체 상환 분할 프로그램, 자동이체 등록 유도, 6개월 무연체 시 자동 재심사 | 실제 연체율 38.9%, 연체 횟수 SHAP +0.26 |
| **고부채 5060 장년층** (27.5%) | "흩어진 빚을 하나로 묶어 이자를 줄이세요" | 대환대출(부채 통합), 부채 감축 상담, 신규 대출은 부채 비율 0.6 이하일 때만 | 부채 0.68이 SHAP이 +로 넘어가는 0.6보다 높음, 소득 최저 |
| **고부채 2030 청년층** (29.2%) | "소득이 오르는 만큼 한도도 함께 오릅니다" | 소액·단기 상품부터 시작, 부채 관리 알림, 소득 증빙 갱신 시 한도 단계 상향 | 소득 SHAP −0.172가 부채 위험을 상쇄, 거절 비율 21.0% |
| **저부채 안정층** (33.7%) | "우수 고객 전용 혜택" | 프리미엄 카드, 대출 한도 상향 제안, 장기 거래 우대 금리 | 실제 연체율 2.9%, 부채 SHAP −0.157 |
| 전체: **연체 1회 고객** | "첫 연체 직후 안내" | 연체 1회 발생 즉시 알림·상담 (2회가 되기 전에) | 0회 → 1회에서 SHAP이 25%p 뜀 |
| 전체: **거절 고객** | 거절 사유 상위 3개를 숫자로 안내 | [`src/app.py`](src/app.py)의 문장 생성(Waterfall 상위 3개)을 심사 화면에 붙임 | 규제 대응: 개별 거절 사유 설명 |

**마케팅 효율이 가장 높을 것으로 보는 군집은 저부채 안정층이다.** 고객이 가장 많고(33.7%), 테스트 고객의 거절 비율이 6.8%로 가장 낮아 신청이 승인으로 이어지기 쉽고, 실제 연체율도 2.9%로 가장 낮아 손실 위험이 작다. 소비 점수도 54.3으로 가장 높다. 다만 이 데이터에는 광고 반응률과 고객당 수익이 없으므로 가설이다. 일부 고객에게 먼저 보내 반응률을 확인해야 한다.

**리스크 관리 원칙**: 나이·소비 점수·카드 수는 판정에서 몫이 합쳐 3.2%뿐이고(SHAP 비중) 생성 규칙에도 없어서 심사 사유로 말하지 않는다. 거절 사유는 행동으로 바꿀 수 있는 세 변수(소득 증빙, 연체 기록, 부채 비율)로만 안내한다.

## 한계

- **군집 구조가 약하다.** Silhouette이 0.13이고 PCA 두 축이 34.6%다. 생성 코드가 변수 6개를 서로 독립으로 만들어 원래 뭉친 무리가 없다. 군집은 자연스러운 무리가 아니라 고객 공간을 나눈 구역으로 읽는다. 변수끼리의 관계를 섞어 없앤 데이터도 Silhouette이 같았다([추가 수행: AutoML](docs/08_automl.md#4-지표가-고른-군집을-믿어도-되나)).
- **확률이 부풀려져 있다.** `class_weight="balanced"` 때문에 실제 연체율은 12%인데 거절 비율은 21.9%다. 확률 값보다 위험 순위로 읽어야 하고, 실제로 쓰려면 확률 보정이 필요하다.
- **SHAP은 인과가 아니다.** 모델이 어떻게 계산했는지를 말할 뿐, "소득을 올리면 연체가 준다"를 증명하지 않는다.
- **가상 데이터다.** 실제 고객 데이터는 변수가 서로 얽혀 있어 해석이 더 복잡해진다.

추가 실험과 후속 방법은 [한계와 추가 실험](docs/03_insight_report.md#한계와-추가-실험)에, 배포한 뒤 분포가 바뀔 때의 대응은 [운영 모니터링과 재학습](docs/04_operations_and_bonus.md#운영-모니터링과-재학습)에 있다.

## 공부용 문서

처음부터 공부한다면 번호 순서대로 읽는다. 문서마다 쉬운 비유, 작은 숫자 예시, 이 저장소의 실제 결과를 함께 적었다.

| 파트 | 무엇을 알 수 있나 |
|---|---|
| [1. 군집화의 원리](docs/01_clustering.md) | 거리와 스케일링, K-Means, K 고르기, PCA, DBSCAN과 Hierarchical. 학습이 어떻게 일어나나 |
| [2. 분류와 SHAP의 원리](docs/02_classifier_and_shap.md) | Random Forest가 확률을 내는 법, SHAP 값 하나를 손으로 계산하기, SHAP 그림 읽는 법, 모델 설명 방법의 계보 |
| [3. 인사이트 리포트 전체](docs/03_insight_report.md) | 최적 K 선정부터 페르소나, Global·Local SHAP, Dependence, 실행 제언, 한계까지 모든 표와 그림 |
| [4. 운영과 보너스](docs/04_operations_and_bonus.md) | 드리프트 감시와 재학습 기준, Streamlit 대시보드, 군집화 알고리즘 비교 |
| [5. 실제 프레임워크와 비교](docs/05_frameworks.md) | 직접 만든 K-Means와 scikit-learn, SHAP 계산 방법, Random Forest와 부스팅 |
| [6. 명세 대조](docs/06_spec.md) | 명세 기준별 결과, 기능 요구 사항 체크, 모호한 문구를 어떻게 읽었나 |
| [7. 복습과 참고 자료](docs/07_review_and_papers.md) | 복습 질문과 짧은 답, 직접 해 보는 순서, 논문 목록과 원문 확인 표 |
| [8. 추가 수행: AutoML](docs/08_automl.md) | 모델을 자동으로 바꿔도 설명이 유지되는지, 군집 지표가 고른 답을 믿어도 되는지 |

## 요구 사항별 위치

명세의 최종 결과물·기능 요구 사항·과제 목표마다 확인할 곳을 정리했다.

| 요구 사항 (명세) | 확인할 곳 |
|---|---|
| `finance_data.csv`를 그대로 사용, 타겟 제외 | [`src/data_gen.py`](src/data_gen.py), [`logs/analysis_clustering.log`](logs/analysis_clustering.log) [1], [데이터 준비](docs/03_insight_report.md#데이터-준비) |
| K-Means 전 스케일링 | `src/steps/analysis_clustering.py`의 `StandardScaler`, 로그 [1] |
| Elbow + Silhouette로 K 선정 | [`figures/cluster_k_selection.png`](figures/cluster_k_selection.png), [최적 K 선정](docs/03_insight_report.md#최적-k-선정) |
| PCA 2차원 산점도 + Explained Variance | [`figures/cluster_pca_scatter.png`](figures/cluster_pca_scatter.png), [`figures/pca_explained_variance.png`](figures/pca_explained_variance.png) |
| 군집 특징과 페르소나 | [군집 요약](docs/03_insight_report.md#군집-요약), [페르소나 정의](docs/03_insight_report.md#페르소나-정의), [`figures/cluster_profile_heatmap.png`](figures/cluster_profile_heatmap.png) |
| Tree 모델 + TreeExplainer | `src/steps/analysis_shap.py`의 `train_model()`, `shap.TreeExplainer` |
| Summary Plot PNG | [`figures/shap_summary.png`](figures/shap_summary.png), [Global SHAP 해석](docs/03_insight_report.md#global-shap-해석) |
| Local 승인/거절 Waterfall·Force | [`figures/shap_waterfall_reject.png`](figures/shap_waterfall_reject.png), [`figures/shap_waterfall_approve.png`](figures/shap_waterfall_approve.png), [`figures/force_reject.html`](figures/force_reject.html), [Local 사례 2건](docs/03_insight_report.md#local-사례-2건) |
| Dependence Plot PNG + 인사이트 2문장 이상 | `figures/shap_dependence_*.png` 3장, [Dependence Plot 인사이트](docs/03_insight_report.md#dependence-plot-인사이트) |
| 그래프의 비즈니스 해석, 군집별 전략 | 그림마다 붙인 해석, [실행 제언](docs/03_insight_report.md#실행-제언) |
| `requirements.txt`에 shap/scikit-learn 버전 | [`requirements.txt`](requirements.txt) |
| 실행 순서 clustering → shap → README | [실행 방법](#실행-방법) |
| (과제 목표) 거리 기반 군집 원리 | [거리와 스케일링](docs/01_clustering.md#거리와-스케일링), [K-Means 따라가기](docs/01_clustering.md#k-means를-작은-숫자로-따라가기) |
| (과제 목표) PC와 원래 변수의 차이 | [군집 요약](docs/03_insight_report.md#군집-요약)의 PCA 그림 읽기, [`figures/pca_loadings.png`](figures/pca_loadings.png), [PCA 쉽게 읽기](docs/01_clustering.md#pca를-쉽게-읽기-주성분-loading-설명된-분산) |
| (추가 분석) Feature Importance와 SHAP의 차이 | [트리 기본 중요도와 SHAP 비교](docs/03_insight_report.md#트리-기본-중요도와-shap-비교), [`figures/importance_compare.png`](figures/importance_compare.png), 로그 [9] |
| (추가 분석) 분포 변화 시 운영 대응 | [운영 모니터링과 재학습](docs/04_operations_and_bonus.md#운영-모니터링과-재학습), [`src/steps/monitoring.py`](src/steps/monitoring.py), [`logs/monitoring.log`](logs/monitoring.log) |
| (과제 목표) Global과 Local의 차이 | [SHAP 그림 읽기](docs/02_classifier_and_shap.md#shap-그림-읽기-summary-waterfall-force-dependence) |
| (과제 목표) 비기술자 전달 | [Local 사례 2건](docs/03_insight_report.md#local-사례-2건)의 "고객에게 하는 설명", [비기술자에게 전하기](docs/03_insight_report.md#결과를-비기술자에게-전하기) |
| (보너스) 대시보드, 알고리즘 비교 | [보너스 과제](docs/04_operations_and_bonus.md#보너스-과제) |

## 파일 구조

```
codyssey_A5-2/
├── src/                                # 코드 (모든 명령은 저장소 맨 위에서 `uv run python src/...`)
│   ├── data_gen.py                     # 명세 코드 그대로: 실행한 폴더(맨 위)에 finance_data.csv 생성
│   ├── common.py                       # 공통 설정: 경로(ROOT = 저장소 맨 위), 변수 목록, 한글 이름, 글꼴, 로그, 그림 저장
│   ├── app.py                          # 보너스 1: Streamlit 대시보드
│   ├── steps/                          # 필수 분석과 운영 시뮬레이션 (이 순서로 실행)
│   │   ├── analysis_clustering.py      #   1단계: 스케일링 → K 선정 → K-Means → PCA → 페르소나
│   │   ├── analysis_shap.py            #   2·3단계: Random Forest → SHAP Global/Local/Dependence → 군집 연결
│   │   └── monitoring.py               #   운영: 드리프트 시나리오, PSI 경보, 재학습 효과
│   └── experiments/                    # 필수 과정 밖: 보너스 2, 비교 실험, 설명 그림, 점검
│       ├── analysis_cluster_compare.py #   보너스 2: Hierarchical(Ward), DBSCAN vs K-Means
│       ├── analysis_automl.py          #   추가 수행: AutoML 방식의 모델·군집 자동 탐색
│       ├── framework_compare.py        #   직접 구현 K-Means, SHAP 계산 방법, 다른 나무 모델과 비교
│       ├── simple_kmeans.py            #   NumPy로 직접 만든 K-Means (비교·그림용)
│       ├── shap_bruteforce.py          #   SHAP을 정의대로 직접 계산해 TreeExplainer와 비교
│       ├── architecture.py             #   모델 구조와 동작 원리 그림 (실제 데이터·모델)
│       ├── xai_lineage.py              #   모델 설명(XAI) 계보 그림
│       └── check_app.py                #   app.py 자동 점검 (Streamlit AppTest)
├── finance_data.csv                    # (git 제외) src/data_gen.py가 만든 데이터
├── figures/                            # 그림 PNG + Force Plot HTML
├── logs/                               # 실행 로그 ("(직접 계산)"이라고 적은 것을 뺀 문서 숫자의 출처)
├── docs/                               # 공부용 문서 01_*.md ~ 08_*.md, 발표 슬라이드 presentation.html
├── artifacts/                          # (git 제외) clustering.joblib, model.joblib
├── setup.sh                            # 준비 스크립트 (source ./setup.sh)
├── pyproject.toml, uv.lock, .python-version, requirements.txt
└── README.md                           # 과정, 분석 결론, 실행 제언
```

**이 순서로 나눈 이유**: 거리를 재는 K-Means에는 스케일링이 먼저 필요하고, SHAP은 학습이 끝난 모델이 있어야 계산할 수 있으며, 대표 고객을 고르려면 군집이 먼저 있어야 한다.

**함수 분리**: 군집화는 `k_search` → `fit_final` → `profile_clusters` → `plot_pca`, 분류와 설명은 `train_model` → `evaluate` → `global_summary` → `explain_case` → `dependence`다. `explain_case`는 고객만 바꿔 거절, 승인, 군집 대표 4명에 같이 쓴다. 데이터 읽기, 로그, 그림 저장은 `src/common.py`에 모아 여러 스크립트가 함께 쓴다.

**가독성**: 로그에 [1], [2]처럼 단계 번호를 붙이고, 문서에서는 그림 바로 아래에 해석을 적었다.

명세는 노트북 또는 스크립트를 허용한다. 이전 과제들과 같이 스크립트로 만들어 `uv run` 한 줄로 처음부터 재현되게 했다. 맨 위 폴더에는 코드 없이 문서·결과·설정만 두고, 코드는 `src/`에 모았다.

## 설치 방법

Python 3.10 이상이 필요하다. 실행 확인은 Python 3.12에서 했다.

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

pip을 쓰면 가상 환경을 먼저 만든다.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

uv가 이미 있으면 아래 명령만으로 가상 환경 생성과 설치를 한 번에 한다(`pyproject.toml`, `uv.lock`, `.python-version` 사용).

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgomp1`은 병렬 계산용이다. 대시보드는 `uv run streamlit run src/app.py` 후 Mac 브라우저에서 `http://localhost:8501`을 연다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgomp1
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
| 2 | `uv run python src/steps/analysis_clustering.py` | 스케일링, K 탐색(2\~10), K-Means, PCA, 페르소나 | `logs/analysis_clustering.log`, `figures/cluster_*.png`, `figures/pca_*.png`, `artifacts/clustering.joblib` |
| 3 | `uv run python src/steps/analysis_shap.py` | Random Forest 학습, SHAP Global·Local·Dependence, 중요도 3종 비교 | `logs/analysis_shap.log`, `figures/shap_*.png`, `figures/force_*`, `figures/importance_compare.png`, `artifacts/model.joblib` |
| 4 | `uv run python src/steps/monitoring.py` | 드리프트 시나리오 4개로 운영 경보와 재학습 효과 시험 (약 1분) | `logs/monitoring.log`, `figures/monitoring_*.png` |
| 5 | `uv run python src/experiments/architecture.py` | 모델 구조·동작 원리 그림 6장 (약 20초) | `logs/architecture.log`, `figures/arch_*.png` |
| 6 | `uv run python src/experiments/shap_bruteforce.py` | SHAP 값을 정의대로 직접 계산(64개 묶음 × 나무 200그루)해 TreeExplainer와 비교 (약 10초) | `logs/shap_bruteforce.log` |
| 7 | `uv run python src/experiments/framework_compare.py` | 직접 구현·다른 계산 방법·Boosting과 비교 (약 30초) | `logs/framework_compare.log`, `figures/framework_compare.png` |
| 8 | `uv run python src/experiments/analysis_cluster_compare.py` | (보너스 2) Hierarchical, DBSCAN 비교 | `logs/analysis_cluster_compare.log`, `figures/compare_*.png` |
| 9 | `uv run streamlit run src/app.py` | (보너스 1) 대시보드. 브라우저에서 `http://localhost:8501` | 화면 |
| 10 | `uv run python src/experiments/check_app.py` | 브라우저 없이 `src/app.py`를 3가지 입력으로 실행해 점검 | `logs/check_app.log` |
| 11 | `uv run python src/experiments/xai_lineage.py` | 모델 설명(XAI) 계보 그림 (데이터·모델 없이 바로 실행) | `figures/xai_lineage.png` |
| 12 | `uv run python src/experiments/analysis_automl.py` | (추가 수행) 모델·군집 자동 탐색, 설명이 유지되는지 확인 (약 2분) | `logs/analysis_automl.log`, `figures/automl_*.png` |

1단계의 출력은 `logs/data_gen.log`로 저장하려면 `uv run python src/data_gen.py | tee logs/data_gen.log`로 실행한다. 2단계는 K마다 시작점(seed)을 5번 바꿔 Silhouette을 다시 재는 안정성 확인 때문에 가장 오래 걸린다(CPU가 한가하면 1\~2분, 바쁘면 10분 이상). 3단계는 GridSearchCV(12조합 × 5겹) 때문에 1\~2분 걸린다.

**재현 방법 (Seed)**
- 데이터: 명세 코드의 `np.random.seed(42)`.
- 그 밖의 모든 난수는 `src/common.py`의 `RANDOM_STATE = 42` 하나로 고정했다: K-Means 시작점, PCA, 학습/테스트 분할, 교차 검증 분할, Random Forest, 보너스 2의 표본 추출.
- K 안정성 확인만 일부러 seed 0\~4를 쓴다.
- 같은 명령을 다시 실행하면 로그의 숫자가 그대로 나온다. "완료 (N초)"와 SHAP 계산 시간만 컴퓨터에 따라 다르다.

`artifacts/`(학습한 모델)와 `finance_data.csv`는 다시 만들 수 있으므로 git에 올리지 않는다(`.gitignore`).
