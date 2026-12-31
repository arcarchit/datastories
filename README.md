# datastories

Code and notes for the posts on [Data Stories](https://architvora.com).

## Notebooks

| Post | Notebook | What it shows |
|---|---|---|
| [Statistical Assumptions](https://architvora.com/2017/01/09/statistical-regression/) | [page](https://arcarchit.github.io/datastories/model_assumptions.html) · [source](notebooks/model_assumptions.ipynb) | Six examples of a broken assumption, with the check and the fix |
| [Power Analysis](https://architvora.com/2021/06/14/power-analysis/) | [page](https://arcarchit.github.io/datastories/power_analysis.html) · [source](notebooks/power_analysis.ipynb) | Sample size, MDE, and what daily peeking does |
| [On Interleaving](https://architvora.com/2020/12/12/on-interleaving/) | [page](https://arcarchit.github.io/datastories/interleaving.html) · [source](notebooks/interleaving.ipynb) | Team-draft interleaving vs an A/B test |
| [Quantile Function (Inverse CDF)](https://architvora.com/2020/10/22/quantile-function-inverse-cdf/) | [page](https://arcarchit.github.io/datastories/quantile_function.html) · [source](notebooks/quantile_function.ipynb) | Sampling, and the 5% quantile of CTR |
| [Central limit theorem](https://architvora.com/2020/08/29/central-limit-theorem/) | [page](https://arcarchit.github.io/datastories/central_limit_theorem.html) · [source](notebooks/central_limit_theorem.ipynb) | When n > 30 is not enough |
| [IR metrics](https://architvora.com/2019/11/20/ir-metrics/) | [page](https://arcarchit.github.io/datastories/ir_metrics.html) · [source](notebooks/ir_metrics.ipynb) | MRR, MAP and NDCG, and where they disagree |
| [VIF and Multicollinearity](https://architvora.com/2019/01/23/vif-and-multicollinearity/) | [page](https://arcarchit.github.io/datastories/vif_multicollinearity.html) · [source](notebooks/vif_multicollinearity.ipynb) | Unstable weights, stable predictions |
| [Oversampling and Under-sampling](https://architvora.com/2019/01/21/oversampling-and-under-sampling/) | [page](https://arcarchit.github.io/datastories/class_imbalance.html) · [source](notebooks/class_imbalance.ipynb) | What resampling changes, and the cross validation leak |
| [Nearest Neighbour Search](https://architvora.com/2018/10/09/nearest-neighbor-search/) | [page](https://arcarchit.github.io/datastories/nearest_neighbour_search.html) · [source](notebooks/nearest_neighbour_search.ipynb) | KD-trees vs dimensions, LSH recall vs cost |
| [Matching is different from ranking](https://architvora.com/2026/10/06/matching-problem-is-different-than-ranking/) | [page](https://arcarchit.github.io/datastories/matching_vs_ranking.html) · [source](notebooks/matching_vs_ranking.ipynb) | Greedy vs λ vs the LP optimum |
| [vLLM fundamentals – paged attention and batching](https://architvora.com/2026/10/05/vllm-fundamentals-paged-attention-and-batching/) | [page](https://arcarchit.github.io/datastories/paged_attention.html) · [source](notebooks/paged_attention.ipynb) | A small KV cache and batching simulator |

## Older notebooks and notes

Posts link to these paths, so please keep the files where they are.

| Post | File |
|---|---|
| [ANOVA Introduction](https://architvora.com/2018/11/15/anova-introduction/) | [ANOVA.ipynb](ANOVA.ipynb) |
| [Probabilistic Clustering](https://architvora.com/2018/10/11/probabilistic-clustering/) | [EM.ipynb](EM.ipynb) |
| [Dynamic Programming for RL](https://architvora.com/2017/10/22/dynamic-programming-for-rl/) | [RL_GridWorld.ipynb](RL_GridWorld.ipynb) |
| [Q-Learning](https://architvora.com/2018/04/16/q-learning/) | [RL_GridWorld.ipynb](RL_GridWorld.ipynb) |
| [Clustering Metrics](https://architvora.com/2019/01/22/clustering-metrics/) | [Silhouette.ipynb](Silhouette.ipynb) |
| [Linear Regression Derivations](https://architvora.com/2018/11/12/linear-regression-derivations/) | [gradient_descent.ipynb](gradient_descent.ipynb) |
| [Hidden Markov Models](https://architvora.com/2018/12/11/hidden-markov-models/) | [hmm.ipynb](hmm.ipynb) |
| [log-linear and log-log regression](https://architvora.com/2020/05/24/log-linear-and-log-log-regression/) | [notebooks/log_linear_models.ipynb](notebooks/log_linear_models.ipynb) |
| [Regression Trees](https://architvora.com/2018/05/01/regression-trees/) | [regression_tree/](regression_tree/) |
| [On multivariate Gaussian](https://architvora.com/2017/06/23/on-multivariate-gaussian/) | [notes/bivariant_gaussian.pdf](notes/bivariant_gaussian.pdf) |
| [Chi Square Test](https://architvora.com/2019/01/21/chi-square-test/) | [notes/chi2.pdf](notes/chi2.pdf) |
| [Gradient Boosting](https://architvora.com/2020/09/26/gradient-boosting/) | [notes/gradient_boost_iitm.pdf](notes/gradient_boost_iitm.pdf) |
| [Principal Component Analysis (PCA)](https://architvora.com/2018/12/05/pca/) | [notes/pca.pdf](notes/pca.pdf) |
| [Hypothesis and T-Distribution](https://architvora.com/2017/03/14/hypothesis-and-t-distribution/) | [notes/t_test.pdf](notes/t_test.pdf) |

## Adding a notebook

1. Put it in `notebooks/` and run it, so that outputs are saved.
2. `python tools/export_html.py notebooks/<name>.ipynb` writes the page to `docs/`.
3. Add a row to the table above and to `docs/index.html`.
