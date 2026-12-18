---
title: "Multicalibration for Unbiased Model-Based Prevalence Estimation"
author:
  - Fridolin Linder^1^
  - Thomas Leeper^1^
  - Daniel Haimovich^1^
  - Niek Tax^1^
  - Lorenzo Perini^1^
  - Milan Vojnovic^1,2^
bibliography: references.bib
csl: chicago-author-date.csl
geometry: margin=1in
fontsize: 12pt
//linestretch: 2
numbersections: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{graphicx}
  - \usepackage{float}
  - \usepackage{amsmath}
  - \usepackage{amssymb}
---

^1^Meta Platforms Inc., ^2^The London School of Economics and Political Science

Corresponding author: Fridolin Linder (fridolin.linder@gmail.com)

## Abstract {.unnumbered}

Political scientists increasingly use classifiers, including large language models (LLMs), to estimate how prevalent a concept is in a population. Standard validation reports discriminative metrics such as accuracy or AUC on a labeled sample, which certify neither unbiased prevalence estimates nor their transport to new populations. Building on @kim2022universal, we show that a *multicalibrated* classifier, calibrated within feature-defined subgroups, needs to be fitted only once and yields unbiased prevalence estimates under any covariate shift the calibrated groups can express, within their support. We demonstrate this mechanism in a simulation and two empirical applications. Multicalibration matters most when the classifier's errors vary with the features. Outside the calibrated features, no method we test is reliable.

**Keywords:** prevalence estimation, multicalibration, covariate shift, quantification, large language models, measurement validity

# Introduction

Machine learning classifiers, and increasingly large language models (LLMs), have become standard tools for measuring political concepts from text, images and administrative records [@benoit2026llm; @ornstein2025parrot; @torres2022learning]. The quantity of interest is often not the label on any single unit but an *aggregate* count or prevalence [@hopkinsking2010nonparametric; @gonzalez2017review; @esuli2023learning].

Such classifiers are typically validated by how well they classify units, using accuracy, $F_1$, AUC or intercoder reliability [e.g., @grimmer2013text; @barbera2021automated; @gilardi2023chatgpt; @tornberg2024bestpractices]. For prevalence estimation this is insufficient. First, a classifier can rank units almost perfectly yet misstate the share of positives, because its false positives and false negatives need not cancel. Second, even a correction estimated on the labeled sample is tied to that sample's population: if a new target sample, such as another sub-corpus or a later period, holds more of the cases the classifier misjudges (covariate shift), errors that canceled in the validation sample no longer do [@adcockcollier2001measurement; @torres2022learning; @decterfrain2022proxy].

Most applied work simply counts the classifier's labels (Classify \& Count) [@esuli2023learning]. There are correction methods, such as Adjusted Classify \& Count [@rogan1978estimating; @saerens2002adjusting] and the classifier-free ReadMe family [@hopkinsking2010nonparametric; @jerzakkingstrezhnev2023improved] that carry class-conditional quantities from the labeled sample to the target. But these do not yield a *reusable* instrument. They address label shift, where only category frequencies change [@tasche2023invariance], but *covariate shift* generally changes those quantities [@tasche2022covariate]. Design-based supervised learning [@egami2023dsl] and prediction-powered inference [@angelopoulos2023prediction] require gold labels drawn from the population being analyzed or, for the latter, a label shift or known covariate-shift weights linking the two. When a single target can be sampled and hand-coded, they are the right tools. Inverse propensity weighting (IPW), which reweights labeled units toward the target [@shimodaira2000improving; @sugiyama2007direct; @tasche2023invariance], shares the covariate-shift assumption but must be re-estimated for each target.

Averaging a classifier's scores gives an unbiased prevalence estimate if the classifier is *calibrated*: among units scored $p$ in the population at hand, a share $p$ are positive [@calibrateextrapolate2024]. But when the classifier's errors vary with covariates, a covariate shift that the score does not capture changes what a given score means, and the calibration curve can move [@tasche2022covariate]. We argue that *multicalibration*, calibration within each of a rich class of feature-defined subgroups [@hebertjohnson2018multicalibration], addresses this problem. A model multicalibrated once on a labeled source sample returns unbiased prevalence estimates on any target whose shift the features capture and that lies within their support. This suits a setting which other corrections do not serve: one labeled sample and many targets, such as the periods of a time series, sub-corpora or subgroups, where hand-coding each target is impractical. This note builds on the theoretical work of @kim2022universal; our contribution is to apply it to prevalence estimation with text classifiers and LLMs, to propose a workflow for applied researchers and to provide evidence on when it helps and when it does not.

# Prevalence Bias Reduction through Multicalibration

Consider a binary outcome $Y \in \{0,1\}$, features $X$, and a predictor $h(X)\in[0,1]$. The estimand is the target prevalence $\pi^*=P^*(Y=1)$, estimated by averaging predictions over unlabeled target observations. We assume (A1) *covariate shift*: $P(X)$ may differ between source and target while $P(Y\mid X)$ is stable, in contrast to *label shift*, which holds $P(X\mid Y)$ fixed [@morenotorres2012unifying]. Here $X$ contains the calibrated metadata and the classifier's output, so A1 requires that the classifier's error rate within each metadata cell be the same in source and target. We also require (A2) overlap: any feature region that occurs in the target also occurs in the source.

The prevalence error of a predictor, $\mathbb{E}[h(X)-Y]$, is not constrained by discriminative metrics: AUC is unchanged by any monotone transformation of the scores, and accuracy counts errors without their sign. E.g., a classifier with 90\% accuracy can misstate prevalence by anything from zero to ten percentage points, depending on how its errors balance.

Calibration can close this gap. If $\mathbb{E}[Y\mid h(X)=p]=p$ for every prediction value $p$, then $\mathbb{E}[h(X)]=\mathbb{E}[Y]$. Partition the population into feature-defined groups $G$ with weights $w_G$, and let $\epsilon_G=\mathbb{E}[h(X)-Y\mid X\in G]$ be the mean signed error in group $G$. Calibration ensures only that these errors cancel under the source weights, $\sum_G w_G\epsilon_G=0$. If covariate shift reweights the groups, the errors stay fixed but the weights change, and the prevalence error becomes $\mathbb{E}^*[h(X)]-\pi^*=\sum_G (w_G^*-w_G)\,\epsilon_G$.

Multicalibration removes these group errors rather than relying on their cancellation. Let $\mathcal{G}$ contain the groups that can be formed from the calibrated features, including their intersections. A predictor $f$ is multicalibrated with respect to $\mathcal{G}$ if $\mathbb{E}[Y\mid f(X)=v,\,X\in G]=v$ for every $G\in\mathcal{G}$ and prediction value $v$ [@hebertjohnson2018multicalibration]. Averaging over $v$ shows that $f$ has zero mean signed error within every group in $\mathcal{G}$. A target shift is captured by $\mathcal{G}$ if it can be expressed as a reweighting of these groups. Setting $\epsilon_G=0$ in the decomposition above then gives $\mathbb{E}^*[f(X)]=\pi^*$ for every captured target within the source's support. @kim2022universal term this the "universal adaptability" guarantee and show that—under any propensity model whose odds the group class can express—the resulting estimate matches the accuracy of IPW up to the multicalibration error.^[The weaker property of *multi-accuracy*, zero mean error within each group, already suffices. SI Section S1.8 explains why we nonetheless recommend multicalibration.]

The guarantee is exact under one further assumption, (A3) representation: the target-to-source density ratio lies in the span of the group indicators. It is approximate in two senses. With finite calibration data, $f$ is only $\alpha$-multicalibrated, with mean signed error at most $\alpha$ within each group, and the prevalence bias on a target satisfying A1--A3 is then bounded by $\alpha$ times the size of the reweighting. If A3 fails, a further error enters, governed by how well the groups approximate the density ratio (SI Section S1.8).

The procedure has four steps:

1. Hand-code a random sample from the source and record $h$ and $X$ for every unit.
2. Fit a multicalibrated predictor $f(h, X)$ on the labeled sample; we use MCGrad [@tax2026mcgrad], a post-hoc gradient-boosting multicalibrator.
3. Estimate each target's prevalence as the mean of $f$ over its units.
4. Check that each target's $X$ lies within the range of the labeled sample (A2), and check targets where A1 or A2 may fail against a small labeled audit sample.

# Simulation

We illustrate the mechanism with a simulation. Each observation has a binary feature $X$ and a continuous signal $U\sim N(0,1)$, and $P(Y=1\mid X,U)=\sigma(a_X+1.5\,U)$ in the calibration sample and all targets, so only $P(X)$ shifts. The classifier's score adds a logit offset for $X=0$ observations only, so it overstates their probability while still discriminating well (AUC $\approx0.89$). Each estimator is fit on 10,000 labeled observations at $P(X=0)=0.5$ and applied to unlabeled targets with $P(X=0)$ from 0.01 to 0.99. We compare MCGrad with Classify \& Count, the Rogan-Gladen adjustment, which corrects the count for the true- and false-positive rates estimated on the labeled sample, and global recalibration by isotonic regression, a monotone map from scores to observed frequencies fitted on the labeled sample (details in SI Section S4).

![](images/figure_sim_lineplot.png){width=88%}

*Figure 1. Relative prevalence bias against the change in $P(X=0)$ from its calibration value of 0.5; thick lines average 50 runs, cropped at $\pm40\%$.*

Classify \& Count overstates prevalence by about 12\% even at the calibration distribution. The corrections fitted on the labeled sample are unbiased there but drift as the mix of $X$ changes: isotonic recalibration maps a score to the same probability regardless of $X$, too high for $X=0$ and too low for $X=1$, so its errors cancel only at the calibration mix. MCGrad calibrates within each value of $X$ and stays within about 2\% throughout.

# Applications

Next we demonstrate the mechanism with two empirical applications. First, we use Claude Opus 4.6^[SI Section S2 replicates the analysis with the open-weights Llama 3.3 70B.] to code 29,998 Comparative Agendas Project texts [@baumgartner2006cap] for whether they concern Law \& Crime, and score its codes against the expert codes. The correction is fitted on 13,399 labeled documents from four sub-populations.^[A much smaller labeled sample is likely sufficient (SI Section S9).] We have the LLM return Yes/No labels and elicited probabilities [@tian2023verbalized], which methods that require a score receive. Multicalibrating either gives similar results (Figure 2); we report the label, which any classifier provides. In the second, a logistic regression predicts employment from 16 sociodemographic features in American Community Survey (ACS) microdata (details in SI Section S3). In both, we construct target scenarios with known covariate shift: an unshifted baseline, within-support reweightings (of countries and document types; of age groups) and out-of-support targets (unseen document types; held-out states). In CAP, the topic's prevalence is 8.1\% at baseline and 7--20\% across scenarios. The reweightings test the mechanism under the assumptions above rather than mimic typical shifts. We model sampling uncertainty by bootstrapping the calibration and target samples, holding the classifier fixed (SI Section S1.9).

![](images/figure_combined_v1.png){width=100%}

*Figure 2. Absolute prevalence error (percentage points) by method and scenario. Markers represent scenarios, horizontal bars their means, and vertical lines 95\% bootstrap intervals. Full results in SI Tables S2--S3.*

Although the LLM discriminates well (per-language AUC 0.94--0.97), Classify \& Count errs by +9.3 to +13.1pp (Figure 2, top), more than doubling prevalence at baseline (17.7\% against 8.1\%). Rogan-Gladen reduces this error within support but misses by +3.3 and +7.0pp outside it.^[SI Tables S2--S3 report SLD [@saerens2002adjusting] and PACC; ReadMe [@hopkinsking2010nonparametric] errs by more than 60pp under some shifts (SI Section S7).] Within support, isotonic recalibration, IPW (with a gradient-boosted propensity model on the multicalibration features and weights trimmed at the 99.9th percentile), and multicalibration of the label or the score are all accurate, with confidence intervals that include zero. Here the LLM's errors vary little with the metadata, so a single unconditional calibration suffices. Outside support every method errs. On Spanish media, whose document type is absent from the source, all covariate-shift corrections miss by 6 to 12pp. On Belgian TV news, multicalibration of the label is the only covariate-shift correction whose interval includes zero ($-1.0$pp, $[-3.2, +1.2]$), potentially because its corrections are learned on features this target shares with the source, such as country and period (SI Table S3).

The survey application reproduces this ordering with a wider spread (Figure 2, bottom). Rogan-Gladen fails by 12--19pp under the age shifts, and Classify \& Count and isotonic regression reach 6--8pp. IPW errs by at most 0.4pp on within-support targets and by 1.0--2.3pp in held-out states; multicalibration errs by at most 0.26pp and 0.87--1.35pp.^[Without trimming, IPW is unstable on the age-skewed targets: the calibration sample is thirty times larger than each target, so a few source observations receive extreme weights (SI Table S2 and Section S3).] Within support, this parity with well-tuned weighting is what @kim2022universal predict. The practical difference is that IPW works here only after trimming and must be re-estimated, diagnosed and tuned for each target, whereas multicalibration is fitted once. Unlike in CAP, the ACS shifts move age, which drives employment (76\% employed at ages 25--54, 17\% at 65+), so group errors are large and heterogeneous, and only feature-conditional calibration removes them.

# Discussion

Discriminative validation shows that a classifier separates classes, not that its prevalence estimates are unbiased. Multicalibration removes prevalence bias in the validation population and keeps it removed as the target shifts along the calibrated features; when the classifier's errors vary little across those features, as for the LLM in CAP, a single recalibration does as well. Unlike IPW, it is fitted once and yields a single instrument for many targets. For a time series, this requires labels from every period, so that each period is a target within the calibrated features. Applying the correction to a later, unlabeled period is a forecast outside them: it is accurate only if the classifier's errors do not change, which held only approximately in our tests (SI Section S10), so such a correction should be checked against a small labeled audit sample. Because it removes error within every calibrated group, not only on average, it also makes group-level estimates comparable: differences in estimated prevalence across countries, languages or sources are not just artifacts of a classifier that errs differently in each.

The guarantee has limits. It holds only along calibrated features, so the calibration data must span the anticipated variation; beyond them error grows, by up to 10 points in our out-of-support targets, for multicalibration as for the other corrections. The features must also be observed for every unit, labeled or not. Text-as-data work usually records the source, date and language, but often not author characteristics. Score-only corrections need no metadata, so our comparison with them is not on equal informational footing; IPW uses the same features as multicalibration. Calibrating on more features widens the guarantee but requires enough labels in each group; our learning curves suggest that a few thousand labels suffice. Finally, the guarantee requires that $P(Y\mid X)$ not change (A1). This fails if, for example, the mix of topics within a metadata cell changes in ways that alter the classifier's errors, and it failed modestly over time in both applications. No calibration on source labels can correct such a change; only labels from the target can detect it. The correction itself does not depend on the kind of classifier: with a fine-tuned multilingual encoder in place of the LLM, the results follow the same pattern (SI Section S11).

# Funding {.unnumbered}

This research was conducted as part of the authors' employment at Meta Platforms, Inc. and received no specific external funding.

# Acknowledgements {.unnumbered}

The authors used Claude Opus 4.6, 4.7, 5, 5.5, and Gemini 3 Pro to assist with literature search, code, data analysis, visualization, and drafting and editing of the manuscript. The authors are entirely responsible for the scientific content of the paper, which adheres to the journal's authorship policy. 

# Data Availability Statement {.unnumbered}

Replication code and data will be deposited in the Political Analysis Dataverse and are available at <https://github.com/facebookresearch/multicalibrated_llm_measurement>. The analyses use Comparative Agendas Project data from Denmark [@capdkquestions], Spain [@capesquestions; @capesmedia], the United States [@wilkerson2025bills] and Belgium [@capbemedia], coded under the CAP master codebook [@jones2025codebook], and American Community Survey microdata [@census2018acspums], accessed through the folktables package [@ding2021retiring]. The Claude Opus 4.6 classifications were obtained through Anthropic's Message Batches API with a pinned model version; all requests and responses are released. Because sampling used the API defaults, they cannot be regenerated exactly, and the released outputs are the reference.

# Competing Interests {.unnumbered}

All authors are employees of Meta Platforms, Inc.; Milan Vojnovic is also affiliated with the London School of Economics and Political Science. Llama 3.3, used in the replication in SI Section S2, is developed by Meta. Niek Tax, Lorenzo Perini, Fridolin Linder, Daniel Haimovich, and Milan Vojnovic are authors of MCGrad [@tax2026mcgrad], the open-source multicalibration method evaluated here. The authors declare no other competing interests.

# References {.unnumbered}
