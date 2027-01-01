# 실제 프레임워크와 비교

직접 만든 K-Means와 scikit-learn, SHAP을 계산하는 여러 방법, Random Forest와 부스팅을 같은 데이터로 비교했다. 라이브러리가 무엇을 더 해 주는지 알 수 있다.

[← 이전: 운영과 보너스 과제](04_operations_and_bonus.md) · [README](../README.md) · [다음: 명세 대조 →](06_spec.md)

## 목차

- [비교 방법](#비교-방법)
- [K-Means: 직접 구현 vs scikit-learn](#k-means-직접-구현-vs-scikit-learn)
  - [원 논문에서: Arthur & Vassilvitskii (2007), Elkan (2003)](#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)
- [SHAP 계산 방법과 중요도 방법](#shap-계산-방법과-중요도-방법)
  - [원 논문에서: Chen 외 (2020), Janzing 외 (2019)](#원-논문에서-chen-외-2020-janzing-외-2019)
- [Random Forest vs Gradient Boosting](#random-forest-vs-gradient-boosting)

## 비교 방법

이 과제는 scikit-learn과 shap을 **사용**했다. 그 라이브러리 안에서 실제로 일어나는 일을 직접 구현과 다른 선택지에 비교해 봤다([`src/experiments/framework_compare.py`](../src/experiments/framework_compare.py), [로그](../logs/framework_compare.log)). 시간은 이 컴퓨터에서 잰 값이라 자릿수만 본다.

![프레임워크 비교](../figures/framework_compare.png)

## K-Means: 직접 구현 vs scikit-learn

| 방법 | 시작점 | inertia (10번) | 반복 횟수 | 시간 | 분석 결과와 같은 정도 (ARI) |
|---|---|---|---|---|---|
| 직접 구현 ([`src/experiments/simple_kmeans.py`](../src/experiments/simple_kmeans.py), NumPy 30줄) | 무작위 고객 4명, 1번 | 평균 43,712 (43,138\~44,292) | 33\~103 | 0.09초 | 0.33 |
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
4. **속도**: sklearn 1회 약 0.04초 vs 직접 구현 1회 0.09초([logs/framework_compare.log](../logs/framework_compare.log)). 같은 계산을 C로 묶어서 한 결과다. 시간은 컴퓨터 상태에 따라 달라진다.

### 원 논문에서: Arthur & Vassilvitskii (2007), Elkan (2003)

위 표에서 sklearn이 직접 구현과 다르게 하는 두 가지(시작점 k-means++, 계산 건너뛰기 Elkan)의 출처다.

**D. Arthur, S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding," SODA 2007.** ([저자 사본](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf))

> "Choose the next center ci, selecting ci = x′ ∈ X with probability D(x′)² / Σ D(x)²." (Section 2.2, p. 3, Step 1b; 분수 기호만 한 줄로 옮김)

D(x)는 고객 x에서 이미 고른 중심 중 가장 가까운 것까지의 거리다. 거리의 **제곱**에 비례해 다음 중심을 뽑으니, 먼 고객일수록 뽑히기 쉽다. 예를 들어 이미 고른 중심에서 거리 1, 2, 3인 고객 세 명이면 뽑힐 확률은 1 : 4 : 9다. 이 과제에서는 k-means++를 1번만 써도 무작위 시작과 품질이 같았다(10번 평균 inertia 43,687 vs 43,692, 위 결과 2). 먼 점을 고르는 장치는 무리가 서로 떨어져 있을 때 힘을 쓰는데, 이 데이터에는 떨어진 무리가 없기 때문이다.

**C. Elkan, "Using the Triangle Inequality to Accelerate k-Means," ICML 2003.** ([AAAI 사본](https://cdn.aaai.org/ICML/2003/ICML03-022.pdf))

> "If a point is far away from a center, it is not necessary to calculate the exact distance between the point and the center in order to know that the point should not be assigned to this center." (Section 1, p. 1)

확실히 먼 중심은 거리를 다시 재지 않고 건너뛴다. 초록은 이 방법이 군집 수가 늘수록 더 효과적이라고 적었다. 이 과제는 군집 4개에 경계가 붙어 있어 건너뛸 것이 적었고, 그래서 elkan이 lloyd보다 느렸다([로그](../logs/framework_compare.log) [1]).

## SHAP 계산 방법과 중요도 방법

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
   - 그래서 고객에게 설명할 때는 **"누구와 비교해서"** 를 함께 말해야 한다. 이 저장소의 설명은 모두 path 기준(기준값 0.500)이다. 연체 횟수는 두 방법 모두 가장 큰 거절 이유였다(+0.338 / +0.410).
3. **MDI·Permutation·SHAP의 차이**는 [트리 기본 중요도와 SHAP 비교](03_insight_report.md#트리-기본-중요도와-shap-비교)에 정리했다.

### 원 논문에서: Chen 외 (2020), Janzing 외 (2019)

결과 2의 "누구와 비교해서" 문제는 SHAP 다음 세대 논문들이 직접 다룬 주제다.

**H. Chen, J. D. Janizek, S. Lundberg, S.-I. Lee, "True to the Model or True to the Data?," 2020.** ([arXiv](https://arxiv.org/abs/2006.16234))

> "Applicants who have been denied loans may want an explanation for why they were denied, and to understand what they would have to change to receive a loan" (Section 4.1, p. 4)

바로 이 과제와 같은 대출 거절 상황을 예로 들어, 이때는 은행이 쓰는 **그 모델의 계산**에 충실한 설명(interventional)이 맞다고 주장했다. 반대로 데이터 속 변수들의 관계에 충실한 설명이 필요한 경우(예: 생물학 연구)에는 관측 분포 방식이 맞다고 했다. 이 저장소는 path 방식(학습 고객이 각 가지로 간 비율로 빈칸을 채움, 기준값 0.500)으로 설명했고, interventional로 바꾸면 고객 #861의 연소득 SHAP이 −0.085 → +0.047로 부호가 바뀐다(위 결과 2). 이 과제는 변수끼리 상관이 거의 없어(최대 0.031) 두 방식의 차이는 대부분 **기준 고객을 누구로 잡았나**(class_weight 무게 반영 여부)에서 나온다. 실제 고객 안내에 쓴다면 이 논문의 주장대로 interventional을 쓰고 기준 고객을 "실제 신청 고객 평균"으로 밝히는 것이 더 맞다.

D. Janzing, L. Minorics, P. Blöbaum, "Feature relevance quantification in explainable AI: A causal problem," 2019([arXiv](https://arxiv.org/abs/1910.13413))도 같은 질문을 인과 관점에서 다뤄, 빠진 변수를 조건부가 아니라 **조건 없는 평균**(interventional)으로 채우는 것이 개념상 맞다고 결론지었다(초록에서 확인).

## Random Forest vs Gradient Boosting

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

---

[← 이전: 운영과 보너스 과제](04_operations_and_bonus.md) · [README](../README.md) · [다음: 명세 대조 →](06_spec.md)
