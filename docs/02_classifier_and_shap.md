# 분류와 SHAP의 원리

연체 확률을 내는 Random Forest가 어떻게 답을 만들고, SHAP이 그 답을 변수별 몫으로 어떻게 나누는지 알 수 있다. SHAP 값 하나를 정의대로 직접 계산해 본다.

[← 이전: 군집화의 원리](01_clustering.md) · [README](../README.md) · [다음: 인사이트 리포트 (전체) →](03_insight_report.md)

## 목차

- [분류 모델 고르기: 왜 Random Forest인가](#분류-모델-고르기-왜-random-forest인가)
- [Random Forest: 나무 200그루의 확률을 평균한다](#random-forest-나무-200그루의-확률을-평균한다)
  - [원 논문에서: Breiman (2001), "Random Forests"](#원-논문에서-breiman-2001-random-forests)
- [Gradient Boosting: 앞 나무가 틀린 만큼을 다음 나무가 고친다](#gradient-boosting-앞-나무가-틀린-만큼을-다음-나무가-고친다)
- [SHAP의 아이디어: 공을 나누는 방법](#shap의-아이디어-공을-나누는-방법)
- [SHAP: 기준값에서 출발해 변수 하나씩 기여를 더한다](#shap-기준값에서-출발해-변수-하나씩-기여를-더한다)
  - [직접 계산해 보기: SHAP 값 하나는 어떻게 나오나](#직접-계산해-보기-shap-값-하나는-어떻게-나오나)
  - [SHAP 그림 읽기: Summary, Waterfall, Force, Dependence](#shap-그림-읽기-summary-waterfall-force-dependence)
  - [원 논문에서: Lundberg & Lee (2017), Lundberg 외 (2020)](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)
  - [SHAP 바로 앞의 방법: LIME (Ribeiro 외 2016)과 Kernel SHAP](#shap-바로-앞의-방법-lime-ribeiro-외-2016과-kernel-shap)
- [모델 설명(XAI) 계보: 이 과제의 방법은 어디쯤인가](#모델-설명xai-계보-이-과제의-방법은-어디쯤인가)
  - [갈래마다 무엇이 바뀌었나](#갈래마다-무엇이-바뀌었나)
  - [이 과제의 결과와 계보의 연결](#이-과제의-결과와-계보의-연결)

## 분류 모델 고르기: 왜 Random Forest인가

코드: `src/steps/analysis_shap.py`의 `train_model()`

| 개념 | 뜻 | 숫자 예시 |
|---|---|---|
| 결정 트리 | "연체 횟수 ≥ 2?" 같은 예/아니요 질문을 이어 붙여 판정 | 연체 ≥ 2 → 예 → 소득 < 4000? → 예 → 위험 |
| 랜덤 포레스트 | 서로 조금씩 다른 트리 200그루의 평균 | 나무 세 그루가 0.9, 0.6, 0.3을 내면 (0.9 + 0.6 + 0.3) ÷ 3 = 0.6 |
| class_weight="balanced" | 적은 쪽(연체 12%)의 틀림에 더 큰 벌점 | 연체 1건 틀림 = 정상 약 7.3건 틀림 (88 / 12) |
| AUC | 연체자와 정상인을 한 명씩 뽑았을 때 연체자에게 더 높은 확률을 줄 확률 | 0.5 = 동전 던지기, 1.0 = 완벽 |

**왜 Random Forest인가**: 명세가 Tree 기반 모델을 요구한다. 트리 모델은 SHAP의 TreeExplainer로 **정확한** SHAP 값을 빠르게 구할 수 있다.

**왜 `credit_score`를 입력에 안 넣나**: `is_overdue`는 "`credit_score`가 하위 15%이고 80% 확률"로 만들어진다. `credit_score`를 넣으면 모델은 그 값 하나만 보고, SHAP도 "점수가 낮아서 거절"이라고만 말한다. 고객에게 "점수를 올리세요"는 설명이 아니다. 대신 점수를 만드는 재료(소득, 연체 횟수, 부채 비율)를 넣으면 "연체가 2번 있어서"처럼 행동으로 바꿀 수 있는 이유가 나온다. 실제로 넣어 본 결과는 [명세에서 확인할 점](06_spec.md#명세에서-확인할-점)에 있다.

**A5-1과의 관계**: 명세는 "Mission 23(A5-1)에서 학습한 모델"을 설명하라고 한다. 이 저장소는 저장소 하나만으로 재현되도록, 같은 데이터와 같은 방식(Random Forest, class_weight, GridSearchCV)으로 모델을 다시 학습해 혼자서도 돌아가게 했다.

**외우기와 배우기: 왜 데이터를 나누나**

지도 학습은 학습 데이터의 정답만 보고 맞춘다. 나무를 끝없이 키우면 규칙 대신 고객 한 명 한 명을 외워, 처음 보는 고객에게는 틀린다(**과적합**). 그래서 역할을 나눴다.

- **교차 검증(CV)**: 학습 8,000명을 5조각으로 나눠, 4조각(6,400명)으로 배우고 남은 1조각(1,600명)으로 점수를 재는 일을 조각을 바꿔 가며 5번 한다.

| 무엇을 | 누가 정하나 | 어떤 데이터로 |
|---|---|---|
| 파라미터 (질문, 기준값, 잎의 비율) | `fit()`이 자동으로 | 학습 8,000명 (교차 검증 중에는 학습 조각 6,400명) |
| 하이퍼파라미터 (나무 깊이, 잎의 최소 인원) | 사람이 후보 12조합을 주고 GridSearchCV가 고름 | 교차 검증의 검증 조각 1,600명 × 5번 (깊이 8, 잎 10명, CV AUC 0.9478) |
| 마지막 성적 | 아무것도 고치지 않음 | 테스트 2,000명 (AUC 0.9422) |

CV AUC와 테스트 AUC는 둘 다 학습에 쓰지 않은 고객으로 잰 점수다. 두 값이 0.006 차이로 비슷하고 모두 높으므로, 처음 보는 고객에게도 통하는 규칙을 배웠다고 볼 수 있다. 외운 정도는 학습 고객의 점수와 비교해서 본다. 학습 AUC는 0.971(직접 계산)로 테스트보다 0.029 높아, 조금 외웠지만 크지 않다.

## Random Forest: 나무 200그루의 확률을 평균한다

![Random Forest](../figures/arch_random_forest.png)

**학습 순서**
1. 학습 고객 8,000명에서 8,000번 복원 추출해 이 나무만의 학습 데이터를 만든다. `class_weight="balanced"`라서 연체 고객은 한 번 뽑을 때 정상 고객보다 약 7.3배 잘 뽑히고, 뽑힌 데이터는 연체와 정상이 거의 반반이 된다.
2. 변수 6개 중 무작위 2개를 후보로 뽑고, 가능한 기준값을 모두 시험해 지니 불순도(1 − 정상 비율² − 연체 비율²)가 가장 많이 줄어드는 질문을 고른다. 비율은 이렇게 뽑힌 데이터에서 센다(여러 번 뽑힌 고객은 뽑힌 횟수만큼 센다).
3. 나뉜 두 칸에서 2를 되풀이한다. 깊이 8에 닿거나, 칸이 연체나 정상 한쪽으로만 채워지거나, 더 나누면 10명보다 작은 잎이 생길 수밖에 없을 때 멈춘다.
4. 잎마다 연체 비율을 적어 둔다. 1\~4를 200번 되풀이한다.

**예측 순서**: 고객을 200그루에 모두 넣고, 도착한 잎의 연체 비율 200개를 평균한다. 0.5 이상이면 거절이다. 고객 #861은 첫 번째 나무에서 질문 8개(연소득 > 4,442.5 → … → 연체 > 1.5 → … → 부채 비율 > 0.355 → 연소득 ≤ 5,843.5)를 지나 0.894인 잎에 도착한다(직접 계산). 나머지 나무까지 평균하면 0.649다.

**그림 읽기**

- **나무 한 그루 = 예/아니요 질문의 사다리**. 첫 번째 나무의 맨 위 질문은 "연소득 ≤ 4,442.5만원?"이다. "예"로 가면 연체 무게 비율이 0.5 → 0.71로, "아니요"로 가면 0.19로 갈린다. 지니 불순도(섞인 정도, 0.5면 반반) 0.5가 한 번의 질문으로 0.41과 0.31로 줄었다. 나무는 이런 질문을 깊이 8까지(잎 116개) 반복한다.
- **나무마다 다르게 만드는 두 장치**: (1) 학습 고객 8,000명을 복원 추출로 다시 뽑아 나무마다 조금씩 다른 데이터로 학습하고, (2) 질문할 때마다 변수 6개 중 √6 ≈ 2개만 후보로 본다. 그래서 200그루의 맨 위 질문이 연소득 64그루, 연체 횟수 63그루, 부채 비율 39그루, 소비 점수 16그루, 나이 14그루, 카드 수 4그루로 나뉜다. 첫 번째 나무 2층에 "나이 ≤ 45.5?"가 나온 것도 후보가 2개뿐이라서다. 이런 우연한 질문은 200그루를 평균하면서 묻힌다.
- **최종 확률 = 200그루의 확률 평균**. 고객 #861에게 200그루가 낸 연체 확률은 0.000에서 1.000까지 흩어지고, 150그루가 0.5 이상이라고 답했다. 평균 **0.6494**가 `predict_proba`의 값과 정확히 같다. 한 그루가 크게 틀려도 나머지와 평균하면 영향이 작아진다.

### 원 논문에서: Breiman (2001), "Random Forests"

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

같은 논문 10절은 "숲은 들여다볼 수 없다"고 인정하고, 숲이 어떤 변수에 기댔는지 재는 방법(Permutation Importance)도 냈다. 이 과제가 그 방법을 실제로 계산한 [트리 기본 중요도와 SHAP 비교](03_insight_report.md#원-논문에서-breiman-2001-10절-strobl-외-2007)에 옮겨 두었다.

## Gradient Boosting: 앞 나무가 틀린 만큼을 다음 나무가 고친다

분석에는 쓰지 않고 Random Forest와 비교하는 데만 썼다. 같은 나무를 쓰지만 합치는 방법이 반대다. Random Forest는 나무를 **따로** 키워 평균하고, Gradient Boosting은 **차례로** 키워 더한다.

1. 모든 고객의 점수를 같은 값에서 시작한다. 점수는 log-odds, 즉 log(연체 확률 ÷ 정상 확률)이다. 0이면 확률 50%이고 클수록 연체 쪽이다.
2. 고객마다 "정답(0/1) − 지금 확률", 즉 지금까지 틀린 만큼을 구한다.
3. 얕은 나무(깊이 4) 하나가 이 오차를 맞히도록 학습한다.
4. 나무의 답을 0.05배(`learning_rate`)로 줄여 점수에 더한다. 조금씩 고쳐야 한 나무의 실수에 끌려가지 않는다.
5. 2\~4를 300번 되풀이하고, 마지막 점수를 시그모이드 1 ÷ (1 + e^(−점수))로 0\~1 확률로 바꾼다.

`HistGradientBoosting`은 순서가 같고, 변수 값을 최대 255칸으로 먼저 묶어 기준값 후보를 줄인 빠른 구현이다. 원 논문은 Friedman(2001)이다([참고 자료](07_review_and_papers.md#참고-자료)). 성능과 SHAP 비중을 비교한 결과는 [Random Forest vs Gradient Boosting](05_frameworks.md#random-forest-vs-gradient-boosting)에 있다.

## SHAP의 아이디어: 공을 나누는 방법

코드: `src/steps/analysis_shap.py`의 `shap.TreeExplainer`

SHAP은 게임 이론의 **Shapley 값**에서 왔다. "팀이 번 상금을 선수마다 공정하게 나누는 법"이다.

**숫자 예시 (선수 2명)**: 아무도 없으면 상금 0, A만 있으면 10, B만 있으면 20, 둘 다 있으면 40.
- A가 먼저 들어오는 순서: A가 더한 몫 10, 그다음 B가 더한 몫 40 − 10 = 30.
- B가 먼저 들어오는 순서: B가 더한 몫 20, 그다음 A가 더한 몫 40 − 20 = 20.
- 두 순서의 평균: A = (10 + 20) / 2 = **15**, B = (30 + 20) / 2 = **25**. 합 15 + 25 = 40 = 전체 상금.

**숫자 예시 (선수 3명)**: 2명일 때는 순서가 2가지라 그냥 반씩 나누면 됐다. 3명이면 순서가 3! = 6가지이고, 여기서 "가중치"가 보인다. 상금표: 아무도 없으면 0, A 10, B 20, C 30, A+B 40, A+C 50, B+C 60, 셋 다 120.

| 들어오는 순서 | A가 더한 몫 | B가 더한 몫 | C가 더한 몫 |
|---|---|---|---|
| A → B → C | 10 | 40 − 10 = 30 | 120 − 40 = 80 |
| A → C → B | 10 | 120 − 50 = 70 | 50 − 10 = 40 |
| B → A → C | 40 − 20 = 20 | 20 | 120 − 40 = 80 |
| B → C → A | 120 − 60 = 60 | 20 | 60 − 20 = 40 |
| C → A → B | 50 − 30 = 20 | 120 − 50 = 70 | 30 |
| C → B → A | 120 − 60 = 60 | 60 − 30 = 30 | 30 |
| **6가지 평균** | (10+10+20+60+20+60)/6 = **30** | (30+70+20+20+70+30)/6 = **40** | (80+40+80+40+30+30)/6 = **50** |

합 30 + 40 + 50 = 120 = 전체 상금이다. A의 몫을 "A 앞에 누가 있었나"로 묶어 보면 가중치가 나온다.
- A 앞에 아무도 없음(A가 첫째): 6가지 중 2가지 → 가중치 **2/6 = 1/3**, 그때 몫 10
- A 앞에 B만: 1가지 → 가중치 **1/6**, 몫 40 − 20 = 20
- A 앞에 C만: 1가지 → 가중치 **1/6**, 몫 50 − 30 = 20
- A 앞에 B와 C 둘 다(A가 마지막): 2가지 → 가중치 **1/3**, 몫 120 − 60 = 60
- A = 1/3 × 10 + 1/6 × 20 + 1/6 × 20 + 1/3 × 60 = 10/3 + 10/3 + 10/3 + 20 = **30** (위 평균과 같다)

일반 공식의 가중치 |S|!(M − |S| − 1)!/M!이 바로 이 "앞에 S가 있는 순서의 비율"이다(M = 3, |S| = 1이면 1!·1!/3! = 1/6). 이 저장소의 변수 6개 모델에서 정의대로 64가지 묶음을 모두 계산해 TreeExplainer와 비교한 결과는 [직접 계산해 보기](#직접-계산해-보기-shap-값-하나는-어떻게-나오나)에 있다.

모델에 옮기면 **선수 = 변수, 상금 = 예측값**이다.

**핵심 공식 (덧셈 성질)**

> 예측 연체 확률 = 기준값(평균 예측) + Σ 변수별 SHAP 값

**숫자 예시**: 기준값 0.30(평균 고객의 예측 확률). 어떤 고객의 SHAP이 연체 횟수 +0.35, 연소득 +0.15, 부채 비율 +0.05, 나머지 −0.02이면 예측 = 0.30 + 0.35 + 0.15 + 0.05 − 0.02 = **0.83** → 거절. 이 저장소의 로그에서 테스트 2,000명 전체로 이 덧셈이 맞는지 검산했다([`logs/analysis_shap.log`](../logs/analysis_shap.log)의 [3] "덧셈 검산").

| 성질 | 뜻 |
|---|---|
| 덧셈 성질 (local accuracy) | SHAP 합 + 기준값 = 예측값. 설명이 예측을 빠짐없이 나눈다 |
| 0 성질 (missingness) | 예측에 안 쓰인 변수의 SHAP은 0 |
| 일관성 (consistency) | 모델이 어떤 변수를 더 많이 쓰도록 바뀌면 그 변수의 SHAP이 줄지 않는다 |

**TreeExplainer vs KernelExplainer**: Shapley 값을 그대로 계산하면 변수 조합 2⁶ = 64가지를 고객마다 다 봐야 한다(변수 20개면 100만 가지). TreeExplainer는 트리 구조를 이용해 이것을 정확하고 빠르게 계산한다(이 저장소: 2,000명에 몇 초). KernelExplainer는 어떤 모델이든 되지만 샘플링으로 근사해서 느리고 부정확하다. 명세가 TreeExplainer를 우선하라는 이유다.

**확률 단위**: 이 저장소의 SHAP은 `predict_proba`(확률) 단위다. "+0.10"은 "연체 확률을 10%p 올렸다"는 뜻이라 비기술자에게 바로 말할 수 있다.

**SHAP과 다른 "중요도"는 무엇이 다른가**

코드: `src/steps/analysis_shap.py`의 `importance_compare()`, 결과: [트리 기본 중요도와 SHAP 비교](03_insight_report.md#트리-기본-중요도와-shap-비교)

같은 질문 "어떤 변수가 중요한가"에 세 가지 다른 자로 답한다. 반 친구 중 누가 축구팀에 중요한지 재는 방법에 비유하면:

| 방법 | 비유 | 이 저장소 결과 (노이즈 변수 3개 합) |
|---|---|---|
| 트리 기본 중요도 (MDI) | 연습 경기에서 **공을 몇 번 만졌나** 센다. 많이 뛰어다닌 선수는 쓸모없는 터치도 점수가 된다 | 5.0% |
| Permutation | 그 선수를 **아무나로 바꿔 넣고** 실제 경기 점수가 얼마나 떨어지나 본다 | 0.2% |
| SHAP | 경기마다 **골에 기여한 몫**을 공정하게 나눈다(앞의 상금 나누기). 몫이 +인지 −인지도 나온다 | 3.2% |

MDI는 학습 데이터에서 센 것이라 우연한 분기까지 점수를 받는다. 나이(50가지 값)처럼 나눌 자리가 많은 변수가 특히 그렇다. Permutation과 SHAP은 새 고객(테스트 데이터)으로 재서 노이즈 변수가 0에 가깝다. **고객 한 명에게 "왜"를 말할 수 있는 것은 SHAP뿐**이다. MDI와 Permutation은 전체에 대한 숫자 하나만 준다.

## SHAP: 기준값에서 출발해 변수 하나씩 기여를 더한다

![SHAP 덧셈](../figures/arch_shap_steps.png)

SHAP은 새 예측 모델이 아니라, 이미 학습한 Random Forest의 답을 변수별 몫으로 나누는 계산이다.

**동작 순서**
1. **기준값**: 변수를 하나도 모를 때의 예측을 구한다. 여기서는 0.500이다.
2. **변수 넣기**: 변수를 하나씩 알려 주면서 예측이 얼마나 움직이는지 본다.
3. **평균**: 움직인 양은 넣는 순서에 따라 달라지므로, 가능한 모든 순서(6! = 720가지)에 대해 평균한다. 이 평균이 그 변수의 SHAP 값이다.
4. **검산**: 기준값에 변수 6개의 SHAP 값을 더하면 모델의 예측 확률과 같다.

**거절 고객 #861**: 기준값 0.500 + 연체 횟수(2회) +0.338 + 부채 비율(0.49) −0.096 + 연소득(4,632) −0.085 + 카드 수 −0.010 + 나이 +0.002 + 소비 점수 +0.001 = **0.649**. `predict_proba`와 같다.

**승인 고객 #6163**: 기준값 0.500 − 0.181(연체 0회) − 0.154(부채 0.22) − 0.150(연소득 4,920) − 0.005 − 0.001 + 0.001 = **0.010**.

TreeExplainer는 나무마다 "이 변수를 모르면 어느 가지로 갈지"를 학습 때 각 가지로 간 고객 비율로 나눠 계산한다. 변수 6개의 모든 조합(2⁶ = 64가지)을 하나씩 돌리지 않고 나무 길을 따라가며 한 번에 정확한 값을 얻는다([공을 나누는 방법](#shap의-아이디어-공을-나누는-방법)의 상금 나누기와 같은 값).

### 직접 계산해 보기: SHAP 값 하나는 어떻게 나오나

위의 덧셈은 결과다. 숫자 하나(예: 연체 횟수 +0.338)가 어떻게 나오는지 정의대로 직접 계산해 TreeExplainer와 비교했다([`src/experiments/shap_bruteforce.py`](../src/experiments/shap_bruteforce.py), [`logs/shap_bruteforce.log`](../logs/shap_bruteforce.log)).

**1단계. 가치 함수 v(S)**: 변수 묶음 S만 알 때의 예측이다. v(S) = E[f(x) | x_S]. 나무 한 그루에서는 아래 [원 논문 발췌](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)의 Algorithm 1대로 구한다. 질문 변수가 S 안에 있으면 고객의 값대로 한쪽 가지로 가고, S 밖이면 양쪽 가지를 다 가서 학습 때 각 가지로 간 무게(sklearn `weighted_n_node_samples`, `class_weight` 반영)로 가중 평균한다. 나무 200그루의 값을 평균하면 모델의 v(S)다. 변수 6개라 S는 2⁶ = 64가지다.
- 아무것도 모를 때 v(∅) = **0.499863** = TreeExplainer 기준값
- 다 알 때 v(전체) = predict_proba (고객 #861: **0.649352**)

**2단계. Shapley 공식**: 변수 i의 SHAP 값은 "i를 넣었을 때 늘어난 만큼" v(S ∪ {i}) − v(S)를, i를 뺀 모든 묶음 S에 대해 가중 평균한 것이다.

> φᵢ = Σ_{S ⊆ N∖{i}} |S|! (M − |S| − 1)! / M! × [v(S ∪ {i}) − v(S)]

가중치는 **변수 6개를 넣는 순서 6! = 720가지 중, i 바로 앞까지 정확히 S의 변수들이 들어와 있는 순서의 비율**이다. S 안의 순서가 |S|!가지, i 뒤의 순서가 (M − |S| − 1)!가지라서 이 식이 나온다. 그래서 SHAP은 "720가지 순서마다 i가 더한 몫의 평균"이고, [공을 나누는 방법](#shap의-아이디어-공을-나누는-방법)의 상금 나누기와 같은 계산이다.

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

**결과: TreeExplainer와 같다.** 64개 묶음 × 200그루를 직접 돈 값과 `shap.TreeExplainer`의 값이 변수 6개 모두에서 일치했다. 최대 차이는 고객 #861 **1.7e-15**, 고객 #6163 **1.4e-15**다(컴퓨터의 반올림 오차 수준). 직접 계산은 고객 한 명에 1.2\~1.4초, TreeExplainer는 0.005초다([SHAP 계산 방법과 중요도 방법](05_frameworks.md#shap-계산-방법과-중요도-방법)).

처음에는 고객 #6163에서 8.1e-5 차이가 났다. sklearn 나무는 입력을 **float32**로 바꾼 뒤 분기 기준과 비교하는데, 부채 비율 0.22는 float32로 정확히 표현되지 않아 기준 근처의 분기 3곳에서 다른 가지로 갔기 때문이다. 직접 계산도 float32로 비교하도록 맞추자 차이가 사라졌다.

### SHAP 그림 읽기: Summary, Waterfall, Force, Dependence

| 그림 | 범위 | 질문 | 읽는 법 | 이 저장소 |
|---|---|---|---|---|
| Summary Plot (beeswarm) | Global (전체) | 어떤 변수가 중요하고, 값이 크면 위험을 올리나 내리나? | 한 점 = 고객 한 명. 가로 = SHAP, 색 = 변수 값(빨강 큼, 파랑 작음). 위에 있을수록 중요 | [`figures/shap_summary.png`](../figures/shap_summary.png) |
| Bar Plot | Global | 변수 순위만 | 평균 \|SHAP\| | [`figures/shap_importance_bar.png`](../figures/shap_importance_bar.png) |
| Waterfall Plot | Local (한 명) | 이 고객은 왜 이 확률인가? | 아래 기준값 E[f(X)]에서 시작해 변수마다 막대만큼 더하고 빼서 맨 위 f(x)에 도착 | [`figures/shap_waterfall_reject.png`](../figures/shap_waterfall_reject.png) |
| Force Plot | Local | 위와 같음 | 빨강(올림)과 파랑(내림) 화살표가 줄다리기해서 멈춘 곳이 예측 | [`figures/force_reject.html`](../figures/force_reject.html) |
| Dependence Plot | 변수 하나 | 이 변수 값이 바뀌면 예측이 어떻게 바뀌나? | 가로 = 변수 값, 세로 = 그 변수의 SHAP. 색 = 함께 영향을 주는 다른 변수 | [`figures/shap_dependence_*.png`](../figures/) |

**Global과 Local의 차이 (숫자 예시)**: 전체 고객에서 "연체 횟수"의 평균 |SHAP|이 1등이어도, 연체 0회이고 소득이 아주 낮은 고객 한 명에게는 "연소득"이 가장 큰 이유일 수 있다. Global은 "은행 정책을 정할 때", Local은 "고객에게 거절 사유를 알려 줄 때" 쓴다.

**Dependence Plot의 세로 퍼짐**: 같은 가로 값(예: 연체 1회)인데 점이 위아래로 퍼져 있으면, 그 변수의 효과가 **다른 변수에 따라** 달라진다는 뜻(상호작용)이다. 색으로 칠한 변수가 그 "다른 변수" 후보다.

**주의 — SHAP은 인과가 아니다**: SHAP은 "모델이 이렇게 계산했다"를 설명한다. "소득을 올리면 실제로 연체가 줄어든다"는 인과 주장은 아니다. 이 데이터는 생성 규칙을 알기 때문에 모델 설명과 실제 규칙을 비교해 볼 수 있다([Global SHAP 해석](03_insight_report.md#global-shap-해석) 참고).

### 원 논문에서: Lundberg & Lee (2017), Lundberg 외 (2020)

> "Additive feature attribution methods have an explanation model that is a linear function of binary variables: g(z′) = φ₀ + Σᵢ₌₁ᴹ φᵢz′ᵢ" (Lundberg & Lee 2017, Section 2, Definition 1)

설명을 **덧셈 하나**로 쓴다. z′ᵢ는 변수 i를 "안다(1) / 모른다(0)", φ₀는 아무것도 모를 때의 값(기준값 0.500), φᵢ는 변수 i의 기여다. [SHAP 덧셈 그림](#shap-기준값에서-출발해-변수-하나씩-기여를-더한다)의 막대 하나하나가 φᵢ다.

> "The explanation model g(x′) matches the original model f(x) when x = hx(x′)." (Section 3, Property 1 (Local accuracy))

모든 변수를 알 때의 설명 합은 **모델의 실제 출력과 같아야 한다**. 고객 #861의 0.500 + 0.149 = 0.649가 `predict_proba`와 같은 것이 이 성질이다. 나머지 두 성질은 **missingness**(없는 변수의 기여는 0)와 **consistency**(모델이 어떤 변수에 더 기대도록 바뀌면 그 변수의 기여는 줄지 않는다)다.

> "Theorem 1 Only one possible explanation model g follows Definition 1 and satisfies Properties 1, 2, and 3" (Section 3)

이 세 성질을 모두 지키는 덧셈 설명은 **하나뿐**이고, 그것이 게임 이론의 Shapley 값이다(변수를 넣는 모든 순서에 대해 그 변수가 더한 몫을 평균한 값, [공을 나누는 방법](#shap의-아이디어-공을-나누는-방법)의 상금 나누기).

> "These are the Shapley values of a conditional expectation function of the original model" (Section 4), 여기서 fx(z′) = f(hx(z′)) = E[f(z) | z_S]

"변수를 모른다"를 **그 변수에 대해 평균을 낸다**로 정의한다. 아는 변수 S만 고정하고 나머지는 평균한 예측값이 E[f(z) | z_S]다.

> "Algorithm 1 finds E[f(x) | xS] by recursively following the decision path for x if the split feature is in S, and taking the weighted average of both branches if the split feature is not in S." (Lundberg 외 2020, Methods 10.1.1)

나무에서 이 평균을 내는 방법이다. 아는 변수로 묻는 가지는 고객의 값대로 따라가고, **모르는 변수로 묻는 가지는 양쪽을 다 가서** 학습 때 각 가지로 간 고객 비율(cover)로 가중 평균한다. 이 과제는 `shap.TreeExplainer(model)`처럼 배경 데이터를 주지 않으므로 shap이 바로 이 방식(`tree_path_dependent`)을 쓴다.

> "Letting T be the number of trees, D the maximum depth of any tree, and L the number of leaves, Tree SHAP has worst case complexity of O(TLD2). This represents an exponential complexity improvement over previous exact Shapley methods, which would have a complexity of O(TLM2M), where M is the number of input features." (Lundberg 외 2020, Methods 10.1)

Shapley 값을 정의대로 구하면 변수 조합 2ᴹ개를 모두 돌아야 하지만, 나무 길을 따라가며 계산하면 변수 수 M이 지수로 들어가지 않는다. 이 과제에 넣으면 T = 200, L ≈ 102, D = 8, M = 6이라 TLD² ≈ 131만, TLM2ᴹ ≈ 783만으로 약 6배 차이다. 변수가 6개뿐이라 차이가 작지만, 변수가 30개면 M2ᴹ/D² ≈ 5억 배가 된다.

### SHAP 바로 앞의 방법: LIME (Ribeiro 외 2016)과 Kernel SHAP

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

LIME은 "근처"의 가중치를 경험으로 정했고, 그래서 덧셈 검산(local accuracy) 같은 성질이 깨질 수 있다. SHAP은 같은 회귀 틀에서 가중치를 Shapley 값이 나오도록 정해 이 문제를 풀었다(Kernel SHAP). 이 과제의 Kernel SHAP이 interventional Tree SHAP과 최대 0.0015 차이로 거의 같았던 것이 이 연결이다([로그](../logs/framework_compare.log) [2]).

이 과제의 고객 #861로 말하면, SHAP의 덧셈 검산(0.500 + 0.149 = 0.649)은 위 [SHAP 원 논문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020)의 세 성질에서 나오는 것이고, LIME은 이 검산이 맞는다는 보장이 없다. Kernel SHAP과 Tree SHAP을 실제로 돌려 시간과 값을 비교한 결과는 [SHAP 계산 방법과 중요도 방법](05_frameworks.md#shap-계산-방법과-중요도-방법)에 있다.

## 모델 설명(XAI) 계보: 이 과제의 방법은 어디쯤인가

![모델 설명(XAI) 계보](../figures/xai_lineage.png)

그림은 [`src/experiments/xai_lineage.py`](../src/experiments/xai_lineage.py)가 그린다. 주황색 상자가 이 과제에서 실제로 계산한 방법(MDI, Permutation, Kernel SHAP, Tree SHAP)이다. 상자는 연도 비율이 아니라 시기별 칸에 놓았다(2001년과 2017년에 방법이 몰려 있어서). 연도는 원문이나 SHAP 2017의 참고문헌 목록에서 확인한 것만 적었고, 선형 계수는 시작 연도를 하나로 정할 수 없어 연도를 적지 않았다.

### 갈래마다 무엇이 바뀌었나

| 갈래 | 질문 | 대표 방법 | 무엇이 바뀌었나 | 이 과제에서 |
|---|---|---|---|---|
| 본래 해석 가능한 모델 | 모델 자체를 읽을 수 있게 만들면? | 선형·로지스틱 회귀 계수, CART 결정 나무(1984) | 계수 하나 = 변수 하나의 무게. 읽기 쉽지만 복잡한 규칙은 못 배운다 | 쓰지 않음. 나무 200그루의 숲은 사람이 읽을 수 없다 |
| 모델 전체의 변수 중요도 | 모델 **전체**에서 어떤 변수가 중요한가? | MDI, Permutation(Breiman 2001), 부분 의존(Friedman 2001), MDI 편향 지적(Strobl 2007) | 학습 때 기록(MDI) → 섞어서 성능을 다시 재기(Permutation). 값의 종류가 많은 변수를 부풀리는 MDI의 문제를 Permutation이 줄였다 | MDI 5.0%, Permutation 0.2%를 노이즈 3변수에 줌 ([트리 기본 중요도와 SHAP 비교](03_insight_report.md#트리-기본-중요도와-shap-비교)) |
| 국소 근사 (모델 무관) | 고객 **한 명** 주변에서 모델을 단순하게 흉내 내면? | LIME(2016) | 어떤 모델이든 "이 고객 근처"만 선형 모델로 맞춘다. 고객 한 명 단위 설명이 처음 쉬워졌다. 다만 근처의 범위·가중치를 사람이 정한다 | 실행 안 함 (명세 밖 라이브러리) |
| 협력 게임 (Shapley) | 예측을 변수들에게 **공정하게 나누면**? | Shapley 값(1953) → Shapley regression(2001) → Shapley sampling(2014) → SHAP·Kernel SHAP(2017) → Tree SHAP(2020) | 몫을 나누는 "공정함"을 세 성질로 정하면 답이 하나뿐(Shapley 값)이다. SHAP은 LIME 등 6가지 방법을 이 하나로 묶었고, Tree SHAP은 나무 모델에서 지수 시간 계산을 다항 시간으로 줄였다 | **분석 전체가 Tree SHAP**. Kernel SHAP과 interventional은 비교용 |
| 기울기 기반 (신경망) | 신경망에서 입력을 조금 바꾸면 출력이 얼마나 변하나? | LRP(2015), DeepLIFT(2017), Integrated Gradients(2017) | 신경망의 기울기를 따라 몫을 나눈다. 빠르지만 신경망 전용 | 해당 없음 (나무 모델) |
| 반사실·행동 제안 | 무엇을 **바꾸면** 결과가 바뀌나? | 반사실 설명(Wachter 2017), Actionable Recourse(Ustun 2019) | "왜?"에서 "어떻게 하면?"으로. 바꿀 수 있는 변수(소득, 부채)만 써서 승인까지의 최소 변화를 찾는다 | 직접 계산 안 함. 대시보드에서 값을 바꿔 보는 것이 가장 가깝다 |
| 기준 분포·인과 | 변수를 "모른다"를 무엇으로 채우나? | Janzing 2019, Chen 2020, 인과 Shapley(Heskes 2020) | 같은 SHAP이라도 빈칸을 채우는 방식에 따라 값이 달라진다는 것을 정리했다 | path와 interventional에서 연소득 SHAP 부호가 반대 ([SHAP 계산 방법과 중요도 방법](05_frameworks.md#shap-계산-방법과-중요도-방법)) |

**한 줄 요약**: "모델 전체의 중요도 순위"(MDI, Permutation) → "고객 한 명의 설명"(LIME) → "고객 한 명의 설명을 공정하게, 더하면 예측이 되도록"(SHAP) → "무엇을 바꾸면 되나"(반사실)로 질문이 바뀌어 왔다. 이 과제는 셋째 단계(Tree SHAP)에 있고, 둘째 단계 이전의 방법(MDI, Permutation)과 나란히 비교했다.

**원문 발췌는 방법을 쓰는 자리에 있다.** 위 갈래의 논문은 그 방법을 계산하거나 해석하는 곳에 붙였다.

| 갈래 | 논문 | 붙인 곳 |
|---|---|---|
| 모델 전체의 변수 중요도 | Breiman 2001 §10, Strobl 외 2007 | [트리 기본 중요도와 SHAP 비교](03_insight_report.md#원-논문에서-breiman-2001-10절-strobl-외-2007) |
| 모델 전체의 변수 중요도 | Friedman 2001 §8.2 (부분 의존) | [Dependence Plot 인사이트](03_insight_report.md#원-논문에서-friedman-2001-부분-의존-그림) |
| 국소 근사 | Ribeiro 외 2016 (LIME) | [SHAP 바로 앞의 방법](#shap-바로-앞의-방법-lime-ribeiro-외-2016과-kernel-shap) |
| 협력 게임 | Lundberg & Lee 2017, Lundberg 외 2020 | [SHAP 원 논문](#원-논문에서-lundberg--lee-2017-lundberg-외-2020) |
| 협력 게임 (설명 시험) | Ribeiro 외 2016 Figure 6, 7 | [Global SHAP 해석](03_insight_report.md#원-논문과-같은-시험-설명이-진짜-중요한-변수를-찾았나) |
| 기준 분포·인과 | Chen 외 2020, Janzing 외 2019 | [SHAP 계산 방법과 중요도 방법](05_frameworks.md#원-논문에서-chen-외-2020-janzing-외-2019) |
| 반사실·행동 제안 | Wachter 외 2017, Ustun 외 2019 | [실행 제언](03_insight_report.md#원-논문에서-wachter-외-2017-ustun-외-2019) |
| 후속 방법 | Heskes 외 2020, Fisher 외 2019 | [이 과제의 한계를 푸는 후속 방법](03_insight_report.md#이-과제의-한계를-푸는-후속-방법) |

### 이 과제의 결과와 계보의 연결

| 이 과제에서 본 것 (숫자) | 계보에서의 위치 | 의미 |
|---|---|---|
| MDI가 노이즈 3변수에 5.0%, Permutation은 0.2% | Breiman 2001 §10, Strobl 2007 | 학습 기록을 더하는 방법(MDI)에서 다시 재 보는 방법(Permutation)으로 넘어간 이유가 이 과제에서도 그대로 나왔다 |
| Kernel SHAP 고객 1명 0.129초, Tree SHAP(path) 0.006초 | Lundberg & Lee 2017 → Lundberg 외 2020 | 모델을 가리지 않는 근사(Kernel)에서 나무 전용 정확 계산(Tree)으로 오며 약 20배 빨라졌다. 변수가 6개뿐이라 Kernel도 거의 정확했다 |
| path와 interventional에서 연소득 SHAP −0.085 vs +0.047 | Chen 2020, Janzing 2019 | SHAP 다음 세대의 핵심 논쟁("빈칸을 무엇으로 채우나")이 이 과제에서도 부호를 바꿀 만큼 컸다 |
| Dependence Plot의 연체 0 → 1회 계단 (부분 의존 +21.4%p, SHAP 평균 +24.9%p) | Friedman 2001의 부분 의존 → SHAP Dependence | 평균 곡선 대신 고객마다 점을 찍어 같은 값에서의 흩어짐(상호작용)까지 보였다 |
| 대시보드에서 연체 0 → 2회로 바꾸면 1.5% → 63.1% | Wachter 2017, Ustun 2019 | "왜?"(SHAP) 다음 질문인 "무엇을 바꾸면?"을 손으로 확인한 셈이다. 자동으로 최소 변화를 찾지는 않는다 |

---

[← 이전: 군집화의 원리](01_clustering.md) · [README](../README.md) · [다음: 인사이트 리포트 (전체) →](03_insight_report.md)
