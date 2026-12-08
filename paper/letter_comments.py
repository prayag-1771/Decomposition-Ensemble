# The seventeen reviewer comments, transcribed from the decision letter for
# Access-2026-53924 dated 05-Dec-2026, exactly as written.

LETTER = [
    (1, 1,
     'The abstract states, "we identified and corrected twelve implementation '
     'issues," whereas the fourth contribution listed in Section I mentions '
     'that "fourteen issues were identified; twelve were corrected, while the '
     'remaining two were retained as design choices." This discrepancy must '
     'be clarified.'),
    (1, 2,
     'The authors acknowledge the use of only two indices, a single forecast '
     'horizon, and one random seed per network; however, the implications of '
     'these choices for the generalizability of the results are addressed '
     'only by a single sentence in the abstract. These limitations should be '
     'explicitly discussed in a dedicated section, and the language used to '
     "frame the study's claims should be adjusted to reflect a more cautious "
     'tone.'),
    (1, 3,
     'The authors state that the PSO returns boundary values '
     '(K=10, α=100) in all decompositions, and that the "optimization '
     'step effectively selects nothing." This undermines the rationale for '
     'the two-stage decomposition design. The reasons for retaining this '
     'step, as well as its impact on the interpretation of the results, '
     'should be discussed.'),
    (1, 4,
     'The abstract mentions that, in full-series decomposition, linear '
     'regression explains 51–60% of the price change for the following '
     'day, whereas under a walk-forward approach, it explains "none." The '
     'numerical equivalent (e.g., the R² value) for "none" should be '
     'provided. The diagnostic result must be supported by a concrete '
     'metric, making the term "none" quantifiable.'),
    (1, 5,
     'The authors state that they employ early stopping based on training '
     'loss rather than validation loss to prevent data leakage. However, '
     'this approach may increase the risk of overfitting. The rationale for '
     'this choice and its potential impact on overfitting should be '
     'discussed.'),
    (1, 6,
     'Protocol A was executed with 50 noise realizations, and Protocol B '
     'with 20; while the authors note that they measured the difference, the '
     'justification provided is limited. The relationship between '
     'computational constraints and the observed difference should be '
     'articulated more clearly.'),
    (1, 7,
     'The TRM architecture is described as a "two-layer latent network, six '
     'times per cycle, for three cycles"; however, the architectural details '
     'are not sufficiently clear for a reader to replicate the model. The '
     'dimensions and cyclic structure of the TRM must be clarified in '
     'detail.'),
    (1, 8,
     'The MDM test was conducted using networks trained with a single random '
     'seed; consequently, model variability is not reflected in the '
     'statistical test. The uncertainty arising from this situation should be '
     'addressed with cautious language when interpreting the results.'),
    (2, 1,
     'The manuscript primarily exposes data leakage in existing '
     'decomposition-based forecasting pipelines; its methodological novelty '
     'and original contribution beyond this evaluation framework remain '
     'limited.'),
    (2, 2,
     'The walk-forward protocol introduces a substantial boundary '
     'distribution shift: training windows are sampled from the interior of '
     'the decomposed series, whereas test windows terminate at the '
     'decomposition boundary. The authors should distinguish the effect of '
     'information leakage from the effect of this train–test mismatch.'),
    (2, 3,
     'The PSO optimization repeatedly selects the parameter boundaries '
     '(K=10, α=100), suggesting that the optimization procedure is '
     'ineffective. Its necessity and impact on the proposed framework should '
     'be reconsidered.'),
    (2, 4,
     'The experiments cover only two stock indices, one ten-year period, and '
     'a one-day forecasting horizon. Broader validation across markets, '
     'market regimes, and forecasting horizons is needed.'),
    (2, 5,
     'Each network is evaluated using only one random seed. Multiple '
     'independent runs are necessary to establish the robustness and '
     'reproducibility of the reported performance differences.'),
    (2, 6,
     'The walk-forward models perform significantly worse than the '
     'persistence baseline across all four price series. The authors should '
     'investigate whether boundary-aware training or alternative causal '
     'decomposition strategies can address this performance degradation.'),
    (2, 7,
     'The statistical analysis relies heavily on the modified '
     'Diebold–Mariano test. The authors should clarify how serial '
     'dependence and multiple pairwise comparisons are handled to ensure the '
     'reliability of the significance claims.'),
    (2, 8,
     'The study uses unadjusted daily high and low prices from a single data '
     'provider. The authors should assess whether the findings remain '
     'consistent with alternative data sources and appropriately adjusted '
     'price series.'),
    (2, 9,
     'The related-work discussion could be broadened to include recent '
     'advances in uncertainty-aware learning, multimodal information fusion, '
     'and personalized data-driven modeling. The following studies may be '
     'considered where their methodological contributions are relevant: '
     '- UA-DAAN: An Uncertainty-aware Dynamic Adversarial Adaptation Network '
     'for EEG-based Depression Recognition. IEEE Transactions on Affective '
     'Computing, 2025, 16(3): 2130–2141. '
     '- MM-LLM for Depression: Towards an Augmented Intelligent Diagnosis and '
     'Intervention by Fusing Multimodal Data and Large Language Models. IEEE '
     'Transactions on Affective Computing, 2026: 1–14. '
     '- R2G 3 Net: A Novel Hierarchical Spatial-Temporal Neural Network with a '
     'Regional-to-Global Fusion Mechanism for Multimodal Emotion '
     'Recognition. IEEE Transactions on Affective Computing, 2026, 17(2): '
     '1774–1787. '
     '- A Novel Personalized Wearable Healthcare Framework: Exploring EEG '
     'Patterns for Depression Monitoring. Frontiers of Computer Science, '
     '2027, 21(5): 2105902.'),
]
