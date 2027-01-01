# 복습과 참고 자료

핵심 질문에 짧게 답하며 이해를 확인하고, 직접 실행해 볼 순서와 각 방법의 원 논문을 찾을 수 있다.

[← 이전: 명세 대조](06_spec.md) · [README](../README.md) · [다음: 추가 수행 AutoML →](08_automl.md)

## 목차

- [복습: 질문과 짧은 답](#복습-질문과-짧은-답)
- [직접 해 보는 순서](#직접-해-보는-순서)
- [참고 자료](#참고-자료)
  - [연습용 공개 신용 데이터](#연습용-공개-신용-데이터)
  - [원문 확인 표](#원문-확인-표)

## 복습: 질문과 짧은 답

| 질문 | 짧은 답 | 근거 |
|---|---|---|
| K-Means 전에 왜 스케일링하나? | 거리가 단위 큰 변수(소득)에 좌우되지 않게 | [거리와 스케일링](01_clustering.md#거리와-스케일링) |
| K는 어떻게 정했나? | Silhouette(우선) → Elbow(보조) → 해석 가능성. 앞 둘이 차이를 못 내서 페르소나가 분명한 K = 4 | [K 고르기](01_clustering.md#k-고르기-elbow와-silhouette), [최적 K 선정](03_insight_report.md#최적-k-선정) |
| Silhouette이 왜 낮나? | 입력 변수가 서로 독립인 균일·정규·포아송 분포라 원래 덩어리가 없음 | [K 고르기](01_clustering.md#k-고르기-elbow와-silhouette) |
| PCA 두 축이 왜 35%뿐인가? | 변수끼리 상관이 0이라 정보가 6방향에 고르게 퍼짐 | [PCA 쉽게 읽기](01_clustering.md#pca를-쉽게-읽기-주성분-loading-설명된-분산) |
| PC1을 "소득"이라고 불러도 되나? | 안 된다. PC는 변수를 섞은 축. 해석은 원래 변수로 | [PCA 쉽게 읽기](01_clustering.md#pca를-쉽게-읽기-주성분-loading-설명된-분산) |
| SHAP 값의 단위와 덧셈 성질은? | 연체 확률(%p). 기준값 + SHAP 합 = 예측 확률 | [공을 나누는 방법](02_classifier_and_shap.md#shap의-아이디어-공을-나누는-방법) |
| Feature Importance와 SHAP은 무엇이 다른가? | MDI는 학습 때 분기 기록(노이즈 변수 5.0%), Permutation은 섞었을 때 성능 하락(0.2%), SHAP은 고객별 확률 기여(3.2%)와 방향. 고객 설명은 SHAP만 가능 | [공을 나누는 방법](02_classifier_and_shap.md#shap의-아이디어-공을-나누는-방법) |
| Random Forest는 확률을 어떻게 내나? | 나무 200그루가 각자 낸 확률의 평균. 고객 #861은 150그루가 0.5 이상, 평균 0.649 | [Random Forest](02_classifier_and_shap.md#random-forest-나무-200그루의-확률을-평균한다) |
| TreeExplainer와 KernelExplainer의 차이는? | Tree는 나무 길을 따라 정확히(고객당 0.006초), Kernel은 조합을 샘플링해 근사(0.13초). 변수 6개라 Kernel도 거의 정확(차이 0.0015) | [SHAP 계산 방법](05_frameworks.md#shap-계산-방법과-중요도-방법) |
| 분포가 바뀌면 어떻게 대응하나? | 매일 거절 비율, 매주 PSI(0.25 경보), 매월 SHAP 비중, 분기마다 도전 모델 재학습. 규칙 변화는 PSI로 안 보여 정기 재학습 필요 | [드리프트와 PSI](04_operations_and_bonus.md#드리프트와-psi) |
| Global과 Local의 차이는? | 전체 정책용 vs 고객 한 명 사유 설명용 | [SHAP 그림 읽기](02_classifier_and_shap.md#shap-그림-읽기-summary-waterfall-force-dependence) |
| TreeExplainer를 쓰는 이유는? | 트리 모델에서 정확하고 빠름. Kernel은 근사·느림 | [공을 나누는 방법](02_classifier_and_shap.md#shap의-아이디어-공을-나누는-방법) |
| 나이, 소비 점수의 SHAP이 왜 0 근처인가? | 생성 규칙에서 연체와 무관한 변수라 모델이 거의 안 씀 | [Global SHAP 해석](03_insight_report.md#global-shap-해석) |
| credit_score를 왜 뺐나? | 타겟을 만든 값이라 순환 설명이 됨 | [분류 모델 고르기](02_classifier_and_shap.md#분류-모델-고르기-왜-random-forest인가) |
| 마케팅 효율이 가장 높을 군집은? | 저부채 안정층. 고객이 가장 많고(33.7%) 거절 비율(테스트 6.8%)과 실제 연체율(2.9%)이 가장 낮다. 반응률 자료가 없어 가설이다 | [실행 제언](../README.md#실행-제언) |

## 직접 해 보는 순서

1. `uv run python src/data_gen.py` → `finance_data.csv`를 열어 행 몇 개를 직접 본다.
2. `uv run python src/steps/analysis_clustering.py` → 로그의 [2]\~[5]를 읽으며 [K 고르기](01_clustering.md#k-고르기-elbow와-silhouette)와 [페르소나를 만드는 방법](03_insight_report.md#페르소나를-만드는-방법)을 다시 본다.
3. `figures/cluster_pca_scatter.png`와 `figures/pca_loadings.png`를 나란히 놓고 [PCA 쉽게 읽기](01_clustering.md#pca를-쉽게-읽기-주성분-loading-설명된-분산)의 "주의"를 확인한다.
4. `uv run python src/steps/analysis_shap.py` → 로그의 "덧셈 검산"을 손으로 한 번 따라 계산해 본다(거절 케이스 기준값 + SHAP 6개).
5. `uv run streamlit run src/app.py`에서 연체 횟수를 0 → 1 → 2로 올리며 Waterfall이 어떻게 바뀌는지 본다. Dependence Plot의 계단과 비교한다.
6. `uv run python src/experiments/analysis_cluster_compare.py` → K-Means와 Ward가 같은 고위험군을 찾는지 본다.
7. `uv run python src/steps/monitoring.py` → 로그 [2]에서 시나리오 C가 왜 경보 없이 지나가는지 [드리프트와 PSI](04_operations_and_bonus.md#드리프트와-psi)와 함께 본다.
8. `uv run python src/experiments/architecture.py` → `figures/arch_*.png` 6장으로 각 모델이 안에서 하는 일을 숫자와 함께 본다.
9. `uv run python src/experiments/framework_compare.py` → 직접 만든 K-Means가 sklearn과 얼마나 같은지, SHAP 계산 방법마다 값이 어떻게 다른지 본다.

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

### 연습용 공개 신용 데이터

과제 밖에서 SHAP을 따로 연습할 때 쓸 수 있는 공개 신용 데이터: [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (둘 다 UCI, CC BY 4.0). 명세가 외부 데이터 병합을 금지하므로 이 저장소에는 쓰지 않았다.

### 원문 확인 표

원문 PDF를 내려받아 텍스트를 뽑은 뒤, 본문의 "원 논문에서" 칸에 옮긴 인용문이 원문에 있는지 직접 확인했다(줄바꿈 하이픈만 정리). 원문을 구하지 못한 논문은 인용 없이 서지와 요약만 적고 "못 함"으로 표시했다. "본문" 링크를 누르면 그 논문을 붙인 절로 간다.

| 방법 | 이 저장소의 코드 | 원 논문 | 원문 확인 |
|---|---|---|---|
| K-Means (배정·이동 반복) | `KMeans(algorithm="lloyd")`, [`src/experiments/simple_kmeans.py`](../src/experiments/simple_kmeans.py) | Lloyd 1982 | 확인 ([본문](01_clustering.md#원-논문에서-lloyd-1982-least-squares-quantization-in-pcm)) |
| "k-means"라는 이름 | | MacQueen 1967 | 못 함 |
| k-means++ 시작점 | `KMeans(init="k-means++")` (sklearn 기본) | Arthur & Vassilvitskii 2007 | 확인 ([본문](05_frameworks.md#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)) |
| Elkan 가속 | [`src/experiments/framework_compare.py`](../src/experiments/framework_compare.py) `algorithm="elkan"` | Elkan 2003 | 확인 ([본문](05_frameworks.md#원-논문에서-arthur--vassilvitskii-2007-elkan-2003)) |
| PCA | `PCA` | Pearson 1901 | 확인 ([본문](01_clustering.md#원-논문에서-pearson-1901-on-lines-and-planes-of-closest-fit-to-systems-of-points-in-space)) |
| PCA ("주성분"이라는 이름) | | Hotelling 1933 | 못 함 |
| Random Forest | `RandomForestClassifier` | Breiman 2001 | 확인 ([본문](02_classifier_and_shap.md#원-논문에서-breiman-2001-random-forests)) |
| 트리 기본 중요도 (MDI) | `model.feature_importances_` ([로그](../logs/analysis_shap.log) [9]) | CART (Breiman 외 1984)의 불순도 감소 | 못 함 (Friedman 2001 §8.1이 출처로 인용하는 것만 확인) |
| MDI의 편향 | 같은 곳 | Strobl 외 2007 | 초록 확인 ([본문](03_insight_report.md#원-논문에서-breiman-2001-10절-strobl-외-2007)) |
| Permutation Importance | `permutation_importance` ([로그](../logs/analysis_shap.log) [9]) | Breiman 2001 §10 | 확인 ([본문](03_insight_report.md#원-논문에서-breiman-2001-10절-strobl-외-2007)) |
| Dependence Plot의 뿌리 (부분 의존) | `shap.dependence_plot` | Friedman 2001 §8.2 | 확인 ([본문](03_insight_report.md#원-논문에서-friedman-2001-부분-의존-그림)) |
| Shapley 값 | [`src/experiments/shap_bruteforce.py`](../src/experiments/shap_bruteforce.py) | Shapley 1953 | 못 함 (SHAP 2017 참고문헌 [6]으로 서지만 확인) |
| SHAP, Kernel SHAP | `shap.TreeExplainer`, `shap.KernelExplainer` ([`src/experiments/framework_compare.py`](../src/experiments/framework_compare.py)) | Lundberg & Lee 2017 | 확인 ([본문](02_classifier_and_shap.md#원-논문에서-lundberg--lee-2017-lundberg-외-2020)) |
| Tree SHAP (path / interventional) | `shap.TreeExplainer(model)`, `feature_perturbation="interventional"` | Lundberg 외 2020 | 확인 ([본문](02_classifier_and_shap.md#원-논문에서-lundberg--lee-2017-lundberg-외-2020)) |
| path와 interventional 중 무엇을 고르나 | [SHAP 계산 방법과 중요도 방법](05_frameworks.md#shap-계산-방법과-중요도-방법)의 결과 2 | Chen 외 2020, Janzing 외 2019 | 확인 ([본문](05_frameworks.md#원-논문에서-chen-외-2020-janzing-외-2019)) |
| LIME (비교만, 실행 안 함) | | Ribeiro 외 2016 | 확인 ([본문](02_classifier_and_shap.md#shap-바로-앞의-방법-lime-ribeiro-외-2016과-kernel-shap)) |
| 반사실 설명, 행동 제안 (비교만) | | Wachter 외 2017, Ustun 외 2019 | 확인 ([본문](03_insight_report.md#원-논문에서-wachter-외-2017-ustun-외-2019)) |
| DBSCAN | `DBSCAN` | Ester 외 1996 | 확인 ([본문](01_clustering.md#원-논문에서-ester-외-1996-dbscan)) |
| Ward 연결 | `AgglomerativeClustering(linkage="ward")` | Ward 1963 | 못 함 |
| Silhouette | `silhouette_score` | Rousseeuw 1987 | 못 함 |

---

[← 이전: 명세 대조](06_spec.md) · [README](../README.md) · [다음: 추가 수행 AutoML →](08_automl.md)
