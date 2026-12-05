# Journal positioning after T809

## Evidence basis

The current retention line is a mechanism study. T800–T802 produced a reproducible old-task loss under a fixed stress protocol and showed that risk-only replay was safe while the positive risk-gated conflict rule did not repair the seed-0 loss. T803–T806 localized executable command drift and tested command and recurrent-state acceptance gates. T807–T809 corrected the arm semantics and tested two seeds. The state-aware arm avoided the command-only loss observed on seed 0, while seed 1 gave 2/2 old-task retention for all three arms. Recent and held-out tasks were safe in both panels. This supports native safety and a useful failure analysis. It does not support a statistically established anti-forgetting advantage.

The manuscript therefore needs to be framed as a bounded mechanism and evaluation study unless a new, independently registered panel supplies repeated-seed superiority, task-family generalization, matched baselines, and a clear effect size. The current record does not justify presenting the method as a definitive continual-RL breakthrough.

## Metric and date convention

Quartiles must be named with their system and edition. Clarivate defines Journal Citation Reports quartiles from rank within a subject category, and JCR does not publish a single universal quartile independent of category. The current IEEE September 2026 title list reports SCIE indexing, JIF quartile, JIF, and CiteScore in one table. The list states that its data are accurate as of 15 September 2026 and can change. CiteScore is a Scopus metric with its own subject category and release cycle. Chinese institutional labels such as 北大核心, CSCD, and CSSCI are separate classifications and should not be conflated with JCR or Scopus quartiles.

## Practical positioning

| Venue | September 2026 JIF status | Fit for the current record |
|---|---|---|
| IEEE Transactions on Control Systems Technology | SCIE, JIF Q2, JIF 4.4, CiteScore 11.1 | The most defensible Q2 direction if the paper is written as a control-policy retention and mechanism study. The current simulation-only evidence still needs stronger repeated-seed and control comparisons. |
| IEEE Robotics and Automation Letters | SCIE, JIF Q2 in the September list, JIF 5.3, CiteScore 10.5 | A possible Q2 route only with a concise robotics contribution and stronger prospective validation. Physical-robot evidence would materially improve fit. |
| IEEE Access | SCIE, JIF Q2, JIF 4.2, CiteScore 9.3 | A realistic broad Q2 fallback for a careful empirical methods paper, subject to the journal's current scope and review. It should not be used to imply that the method has beaten continual-learning baselines. |
| IEEE Transactions on Intelligent Transportation Systems | SCIE, JIF Q1, JIF 9.1, CiteScore 20.5 | A stretch venue. The present work lacks transportation-system validation and a cross-seed, broad-task retention result. |
| IEEE Transactions on Robotics | SCIE, JIF Q1, JIF 11.1, CiteScore 20.0 | A stretch venue. The current evidence is a simulator mechanism study without a broad robotics result or physical validation. |
| IEEE Transactions on Neural Networks and Learning Systems | SCIE Q1 in current IEEE listings | A stretch venue requiring a stronger general continual-learning contribution, independent baselines, multiple seeds, and evidence beyond one simulator family. |

The sensible present claim is “Q2-targetable after narrowing the contribution and making the negative controls central.” A Q1 submission can be attempted as a stretch, but the current evidence alone does not support calling it Q1-ready. Journal quartile is a property of the journal and edition, not a prediction of acceptance or a guarantee of paper quality.

## Minimum work that would change the positioning

1. Freeze a prospective panel before outcomes and evaluate at least three independent seeds across several old, recent, and held-out task families.
2. Compare the state-aware method with unprojected replay, command-only gating, and a capacity- and compute-matched continual-RL baseline.
3. Report old-task retention, new-task success, held-out success, collision and timeout intervals, and per-seed effect sizes. A single seed-0 rescue is insufficient.
4. Add an action-conditioned recovery acquisition experiment with a held-out validation set. Existing replay and projection results constrain drift but do not demonstrate a newly learned recovery skill.
5. Keep the simulator scope explicit and add physical or benchmark transfer evidence before targeting robotics or transportation Q1 venues.

The full prospective gate is recorded in `Q1_READINESS_PLAN_20261205.md`. It requires five independent seeds, three task families, four frozen arms, matched interaction and compute, per-seed effect sizes, and a nonzero update acceptance rate. The plan is not an experiment registration and does not launch native work.

## Sources

- Clarivate, Journal Citation Reports quartile definitions. https://supportcenter.clarivate.com/s/article/Journal-Citation-Reports-Quartile-rankings-and-other-metrics?language=en_US
- Clarivate, 2026 Journal Citation Reports release. https://ir.clarivate.com/news-events/press-releases/news-details/2026/Clarivate-Releases-Journal-Citation-Reports-2026/default.aspx
- IEEE Open, September 2026 IEEE Title List with SCIE, JIF quartile, JIF, and CiteScore. https://open.ieee.org/wp-content/uploads/IEEE-Title-List-September-2026-CAPES.pdf
- Elsevier, CiteScore 2025 release. https://www.elsevier.com/en-gb/products/scopus/resources/introducing-citescore-2025
- Scopus Support, CiteScore and subject-category reporting. https://service.elsevier.com/app/answers/detail/a_id/14880/supporthub/scopus/

