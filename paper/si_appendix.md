---
title: "Supplementary Material: Multicalibration for Unbiased Model-Based Prevalence Estimation"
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
header-includes:
  - \usepackage{booktabs}
  - \usepackage{amsmath}
  - \usepackage{amssymb}
---

^1^Meta Platforms Inc., ^2^The London School of Economics and Political Science

# SI Appendix

## S1. Formal Definitions of Prevalence Estimation Methods

This section defines the prevalence estimation methods used in the simulation and the applications. The simulation compares seven of them (Figure S3); main-text Figure 1 shows four of them, with Classify \& Count at two thresholds.

**Setup.** Let $h(X) \in [0,1]$ denote the classifier's probabilistic prediction for input $X$, with true label $Y \in \{0,1\}$. The goal is to estimate the target prevalence $\pi^* = P^*(Y=1)$ using only unlabeled target data $\{X_i^*\}_{i=1}^n$ and calibration parameters estimated from a labeled source dataset.

### S1.1 Uncalibrated Averaging

$$\hat{\pi}_{\text{raw}} = \frac{1}{n} \sum_{i=1}^n h(X_i^*)$$

### S1.2 Classify & Count

Given a threshold $\tau$ chosen on calibration data:
$$\hat{\pi}_{\text{CC}} = \frac{1}{n} \sum_{i=1}^n \mathbf{1}[h(X_i^*) \geq \tau]$$

In the simulation, we report Classify \& Count at two thresholds: $\tau=0.5$, the default decision rule, and the score quantile at which $\hat{\pi}_{\text{CC}}$ reproduces the prevalence of the calibration sample. The second is itself a correction fitted to the labeled sample. In the ACS application, $\tau$ is this prevalence-matched threshold; in the Llama replication (Section S2), $\tau$ maximizes Youden's $J$ on the calibration set ($\tau\approx$ 0.994). For Claude Opus, Classify \& Count uses the Yes/No label directly.

### S1.3 Rogan-Gladen (Adjusted Count)

$$\hat{\pi}_{\text{RG}} = \frac{\hat{\pi}_{\text{CC}} - \widehat{\text{FPR}}}{\widehat{\text{TPR}} - \widehat{\text{FPR}}}$$

where $\widehat{\text{TPR}}$ and $\widehat{\text{FPR}}$ are estimated from calibration data at threshold $\tau$ [@rogan1978estimating]. In the simulation, $\tau=0.5$; in the applications, $\tau$ is as for Classify \& Count (Section S1.2).

### S1.4 Probabilistic Adjusted Classify & Count (PACC)

$$\hat{\pi}_{\text{PACC}} = \frac{\bar{h} - \hat{\mu}_0}{\hat{\mu}_1 - \hat{\mu}_0}$$

where $\bar{h} = \frac{1}{n}\sum_i h(X_i^*)$, $\hat{\mu}_1 = \hat{\mathbb{E}}[h(X)|Y=1]$, and $\hat{\mu}_0 = \hat{\mathbb{E}}[h(X)|Y=0]$ are estimated from calibration data [@gonzalez2017review].

### S1.5 SLD (EMQ)

The Saerens-Latinne-Decaestecker algorithm iterates:

1. Initialize $\hat{\pi}^{(0)}$ from the source prevalence.
2. E-step: Adjust posteriors for the new prior:
$$\tilde{h}_i^{(t)} = \frac{(\hat{\pi}^{(t)} / \pi_s) \cdot h(X_i^*)}{(\hat{\pi}^{(t)} / \pi_s) \cdot h(X_i^*) + ((1-\hat{\pi}^{(t)}) / (1-\pi_s)) \cdot (1 - h(X_i^*))}$$
3. M-step: $\hat{\pi}^{(t+1)} = \frac{1}{n}\sum_i \tilde{h}_i^{(t)}$
4. Repeat until convergence [@saerens2002adjusting].

SLD requires $h$ to be a calibrated posterior in the source population. We therefore run it on the isotonic-recalibrated scores $m(h(X))$ of S1.6, not on the raw scores, in the simulation and in all applications; on raw scores its bias would conflate miscalibration with the failure of the label-shift assumption.

### S1.6 Global Calibration

Global calibration fits a monotone map $m$ from scores to probabilities by isotonic regression of $Y$ on $h(X)$ in the calibration data, and estimates $\hat{\pi}_{\text{iso}} = \frac{1}{n}\sum_i m(h(X_i^*))$. The same estimator is used in the simulation and in both applications. Because $m$ depends on the score alone, it is calibrated at the calibration sample's feature mix but not within feature-defined groups whose scores overlap.

### S1.7 Multicalibration

In the simulation and in both empirical applications, we use MCGrad [@tax2026mcgrad], a multicalibration algorithm based on gradient boosting. MCGrad operates in logit space: given a base predictor $f_0(X)$ with logit $F_0(X) = \text{logit}(f_0(X))$, it iteratively fits gradient boosted decision trees (GBDTs) on the residuals between labels and current predictions. At each round $t$, a GBDT $g_t$ is trained with the current logit predictions as `init_score` and with the feature matrix consisting of the segment features (categorical and numerical) augmented by the current logit prediction as an additional input feature. The logit predictor is then updated as $F_{t+1}(X) = \kappa_t \cdot (F_t(X) + g_t(X))$, where $\kappa_t$ is a single scalar unshrinkage factor estimated by a one-parameter logistic regression of the labels on the combined logit $F_t(X) + g_t(X)$, applied to the full running logit rather than to the increment alone. Because $\kappa_t$ is fit to maximize fit of the combined logit to the labels at each round, it counteracts the shrinkage induced by the GBDT learning rate without disturbing the relative structure the trees discovered; @tax2026mcgrad give conditions under which the resulting sequence reduces multicalibration error. By including the prediction as a feature, GBDT splits naturally discover miscalibrated regions in the joint space of features and score levels, thereby approximating multicalibration without requiring explicit group specification. The number of rounds is chosen by cross-validated early stopping (five folds by default) to prevent overfitting. When the classifier returns only a label, as in the Opus Yes/No condition, the base predictor $f_0$ is the calibration-sample frequency of the positive class given the label, $\hat P(Y=1\mid \text{label})$, and the label also enters as a feature. If early stopping selects no boosting rounds, which happens with small calibration samples (Section S9), the estimate therefore reduces to this simple label-based correction rather than to a constant. MCGrad uses LightGBM as the GBDT implementation. See @tax2026mcgrad for theoretical results and deployment details. Our claims are algorithm-agnostic: any procedure producing a multi-accurate, a fortiori multicalibrated, predictor over the feature class delivers the same guarantee, and several exist [@hebertjohnson2018multicalibration; @gopalan2022omnipredictors; @detommaso2024mcllm]. An open-source implementation of MCGrad is available at <https://mcgrad.dev>.

### S1.8 Multi-accuracy versus multicalibration

The main text states the universal-adaptability guarantee for a multicalibrated predictor and computes one with MCGrad. The property strictly required for prevalence estimation is weaker. Let $e(X,Y)=f(X)-Y$. A predictor is *multi-accurate* with respect to a group class $\mathcal{G}$ if
$$\mathbb{E}[\mathbf{1}\{X\in G\}e(X,Y)]=0 \qquad \text{for every }G\in\mathcal{G}.$$
This is equivalent to zero mean signed error within every group of positive probability. Multicalibration implies this condition by averaging $\mathbb{E}[Y\mid f(X)=v,X\in G]=v$ over the prediction values $v$ within each group.

Let $P$ and $P^*$ denote the source and target populations, and let $r(X)=dP_X^*/dP_X$ be their density ratio. Under covariate shift and overlap,
$$\mathbb{E}^*[f(X)-Y]=\mathbb{E}[r(X)e(X,Y)].$$
Suppose the target shift is representable by the group class, meaning that for some $G_1,\ldots,G_J\in\mathcal{G}$ and coefficients $a_1,\ldots,a_J$,
$$r(X)=\sum_{j=1}^J a_j\mathbf{1}\{X\in G_j\}.$$
Multi-accuracy then gives
$$
\mathbb{E}^*[f(X)-Y]
=\sum_{j=1}^J a_j\mathbb{E}[\mathbf{1}\{X\in G_j\}e(X,Y)]
=0.
$$
Thus one source-fitted predictor is unbiased for every target whose density ratio lies in the linear span of the calibrated group indicators [@kim2022universal]. For a single fixed target, only the weaker condition $\mathbb{E}[r(X)e(X,Y)]=0$ is necessary.

The same argument gives an approximate result. If a function $g$ in the span of the group indicators approximates $r$, then
$$
\left|\mathbb{E}^*[e(X,Y)]\right|
\leq \left|\mathbb{E}[g(X)e(X,Y)]\right|
+\mathbb{E}[|r(X)-g(X)|],
$$
where the final term uses $|e(X,Y)|\leq1$. The first term reflects remaining multi-accuracy error and the second reflects how well the calibrated group class represents the target shift. If $f$ is $\alpha$-multi-accurate, that is, $|\mathbb{E}[\mathbf{1}\{X\in G\}e(X,Y)]|\leq\alpha$ for every $G\in\mathcal{G}$, and $g=\sum_j a_j\mathbf{1}\{X\in G_j\}$, the first term is at most $\alpha\sum_j|a_j|$: finite-sample error enters in proportion to the size of the reweighting. This is the sense in which the main text calls the guarantee approximate.

Multicalibration remains the more useful practical target. It also controls calibration within score levels and therefore applies when selection or downstream analysis depends on the model's own scores. MCGrad [@tax2026mcgrad] approximates this property using the feature and score interactions learned by gradient-boosted trees (Section S1.7). Other procedures can provide the same population guarantee if they achieve the required group-level residual balance [@hebertjohnson2018multicalibration; @gopalan2022omnipredictors; @detommaso2024mcllm].

### S1.9 Estimation and implementation details

**Simulation.** The data-generating process is given in the main text: $X\sim\text{Bernoulli}(1-P(X=0))$, $U\sim N(0,1)$ independent of $X$, $P(Y=1\mid X,U)=\sigma(a_X+bU)$ with $a_0=-2$, $a_1=1.5$, $b=1.5$, and classifier score $h=\sigma(a_X+bU+\delta_X)$ with $\delta_0=0.8$, $\delta_1=0$. Each of the 50 runs draws a fresh calibration sample of $n=10{,}000$ at $P(X=0)=0.5$, fits every estimator once, and evaluates bias and RMSE on 20 fresh unlabeled targets of $n=10{,}000$ with $P(X=0)$ evenly spaced in $[0.01,0.99]$. Bias is relative to each target sample's realized prevalence. MCGrad uses $X$ as its single categorical feature with default hyperparameters. Definitions of all seven methods are in Section S1.

**Comparative Agendas Project.** The two campaigns (binary Yes/No and direct probability elicitation) were run separately to avoid anchoring. Benchmark implementations: Rogan-Gladen uses TPR/FPR estimated on the calibration set; IPW estimates the calibration-vs-target propensity with a default LightGBM classifier, the learner underlying MCGrad, on the same features MCGrad uses (country, document type, party, decade, and length), cross-fitted over five folds; isotonic regression is fit on the scores. IPW trim caps the weights at their 99.9th percentile among calibration units. Per-scenario prevalence error is in Table S3; the ReadMe comparison is in Section S7 and the Llama 3.3 70B replication in Section S2.

**Claude Opus 4.6 elicitation.** The CAP sample contains 30,000 documents, 5,000 from each of the six sub-populations. We classified them with Claude Opus 4.6 (Anthropic, model identifier `claude-opus-4-6`) through Anthropic's Message Batches API on 13 December 2026, one document per request. Each request contained only the prompt template below, filled with the document's language and text; there was no system prompt, no tools and no file access, and a programmatic check ensured that only the document identifier, text and language entered a request. Thinking was disabled and sampling parameters were left at the API defaults. Texts were truncated to their first 4,000 characters. The two campaigns were run as separate batches with the following prompts, where `{language}` is the document's language, `{text}` the document, and `{codebook}` the CAP master-codebook definition of Law \& Crime [@jones2025codebook] given below.

> *Binary campaign:* The following text is in {language}. Does it primarily fall under the policy topic "Law and Crime" as defined by the Comparative Agendas Project? {codebook} Text: {text} Answer Yes or No.

> *Probability campaign:* The following text is in {language}. Consider whether it primarily falls under the policy topic "Law and Crime" as defined by the Comparative Agendas Project. {codebook} Text: {text} Without first deciding Yes or No, directly estimate the probability that this text is about Law and Crime. Provide P(Yes) and P(No) as your true belief probabilities, summing to 1.0. Respond in exactly this format: P(Yes): [0.XX] P(No): [0.XX]

> *Codebook definition:* Law and Crime includes: general law, crime, and family issues; law enforcement agencies including border, customs, and specialized enforcement agencies; white collar crime, organized crime, counterfeiting, fraud, cyber-crime, and money laundering; illegal drug crime and enforcement, criminal penalties for drug crimes, and international efforts to combat drug trafficking; court administration, bail, pre-release, fines, and legal representation; prisons, jails, and parole systems; juvenile crime and justice, and efforts to reduce juvenile crime and recidivism; child abuse, child pornography, sexual exploitation of children, and parental kidnapping; family issues, domestic violence, child welfare, and family law; domestic criminal and civil codes; crime control, prevention, and impact of crime; and police and domestic security responses to terrorism.

The score is the elicited P(Yes). Fifty probability requests, mostly very short Danish questions on which the model explained its reasoning before answering, reached the output limit and were re-sent once with a higher limit. Three requests were declined by the model, all on documents whose expert code is negative; they are excluded, leaving 29,998 documents. Because the model is proprietary and sampling used the API defaults, the classifications cannot be regenerated exactly; we release every request and response, and the Llama 3.3 70B analysis (Section S2) can be reproduced in full.^[An earlier run of these classifications through Claude Code sub-agents, whose input files also contained the expert codes, was discarded and is not used.]

**CAP data sources.** All CAP files were downloaded from comparativeagendas.net on 2 March 2026: Danish parliamentary questions [@capdkquestions], Spanish oral questions (release 19.1) and El País and El Mundo front pages [@capesquestions; @capesmedia], U.S. congressional bills (release 19.3) [@wilkerson2025bills], and Belgian television news and *De Standaard* newspaper stories [@capbemedia]. None carries a DOI. As requested by the data providers: the data in the Danish Policy Agenda Project were collected by Christoffer Green-Pedersen and Peter Bjerre Mortensen with support from the Danish Social Science Research Council and the Research Foundation at Aarhus University. The Spanish data were originally collected by Laura Chaqués-Bonafont, Anna M. Palau and Luz M. Muñoz, with the collaboration of graduate students and the financial support of the Spanish Ministry of Innovation and Science and AGAUR. The Belgian data were collected by Stefaan Walgrave and his collaborators (Jeroen Joly, Anne Hardy, Brandon Zicha, Julie Sevenans, and Tobias Van Assche), with funding from the European Science Foundation (07-ECRP-008), the Flemish National Science Foundation (G.0117.11N) and the Belgian Federal Science Policy (IUAP P7/46). Neither the funders nor the original collectors of the data bear any responsibility for the analysis reported here.

**American Community Survey.** Training states are TX, MI, PA, OH, IL, GA, NC, VA (2016--2018); held-out test states are CA, NY, FL, WA, AZ, CO, with in-distribution test $n\approx 920{,}000$. Age-shifted targets are produced by importance-weighted resampling. Post-hoc calibration uses isotonic regression and MCGrad with categorical and numerical features. The 2016--2018 1-Year person files [@census2018acspums] were downloaded through folktables [@ding2021retiring] on 14 April 2026.

**Uncertainty.** Intervals for the CAP and ACS applications come from a nonparametric bootstrap that holds the classifier fixed (the Opus outputs; the ACS logistic regression), so they reflect sampling variability of the labeled calibration data and of the targets, conditional on the measurement device. Each replicate resamples with replacement the calibration set (for CAP, within each sub-population), the in-distribution test pool, and the out-of-distribution targets; redraws the reweighted scenarios from the resampled pools with a new seed; refits every estimator, including MCGrad, isotonic regression, the Rogan-Gladen rates and the IPW propensity models; and records the signed error against that replicate's realized target prevalence. Calibration observations drawn more than once enter as a single row weighted by their count rather than as repeated rows: MCGrad selects its number of boosting rounds by cross-validation and IPW cross-fits its propensity model, and repeated rows would fall on both sides of a fold, favoring overfitted fits. Point estimates are from the original samples. We report 95\% percentile intervals from 500 replicates for CAP (`cap_analysis/opus/bootstrap_cap_opus.py`) and 50 for ACS (`acs_analysis/bootstrap_acs.py`), where each replicate refits IPW on 20,000-observation targets against the 644,000-observation calibration set. Percentile intervals, rather than normal intervals, are needed because the IPW errors are heavy-tailed on the age-skewed ACS targets.

## S2. Robustness: Replication with Open-Weight LLM (Llama 3.3 70B)


The main text reports results using Claude Opus 4.6 as the LLM measurement device. To verify that the findings are not specific to a particular model, we replicate the CAP analysis using Llama 3.3 70B Instruct [@meta2024llama33], a model in the Llama 3 family [@llama2024herd] (4-bit NF4 quantized, run on a single A100 80GB GPU). For each document the model is prompted with the CAP codebook definition of Law \& Crime and asked to answer Yes or No. We record the generated answer and the first-token probability $h(X)=P(\text{Yes})/(P(\text{Yes})+P(\text{No}))$.

### S2.1 Data and Calibration

The Llama analysis uses the full 105,000-document sample (15,000 per sub-population for Denmark questions, Spain questions, U.S. bills, and Belgium newspaper; 30,000 for Spanish media; 15,000 for Belgian TV). The calibration set ($n \approx 40{,}000$) is drawn equally from the four in-distribution sub-populations. MCGrad is calibrated with categorical features (country, document type, party) and one numerical feature (decade). Because this analysis draws on the larger sample, its expert-coded true prevalences differ slightly from Table S3; these are sampling differences in the gold standard.

### S2.2 Results

The first-token probabilities are highly concentrated at the extremes: 23\% of documents score exactly 0 or 1, and 52\% lie within $5\times10^{-5}$ of a boundary. As in the main text, MCGrad multicalibrates the Yes/No answer, starting from the calibration-sample frequency of the positive class given the answer (Section S1.7). Table S1 also reports MCGrad on the probabilities, clipped to $[0.01, 0.99]$.

| Scenario | True | CC | RG | SLD | IPW | Iso. | MC (label) | MC (score) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 8.5% | +19.9 | -0.3 | -0.3 | -0.3 | -0.3 | -0.2 | -0.2 |
| Country shift | 8.9% | +19.1 | +1.8 | +3.0 | -0.4 | +0.5 | -0.2 | -0.1 |
| Doc-type shift | 6.7% | +27.8 | +6.5 | +5.2 | -0.2 | +2.5 | +0.0 | +0.1 |
| Spain media | 19.3% | +17.3 | +2.8 | +0.6 | -11.0 | -7.6 | -7.4 | -5.7 |
| Belgium TV | 11.1% | +15.0 | +1.4 | +3.7 | -2.5 | -0.3 | -2.4 | -1.6 |

*Table S1: Prevalence estimation error (pp) for Law \& Crime using Llama 3.3 70B. CC = share of Yes answers; RG and SLD use the probability thresholded at $\tau\approx0.994$ (Youden's $J$) and the isotonic-recalibrated probabilities (Section S1); IPW = cross-fitted gradient-boosted propensity model on country, document type, party, and decade; Iso. = isotonic regression on the probabilities; MC (label) = MCGrad on the Yes/No answer; MC (score) = MCGrad on the clipped probabilities. Produced by `cap_analysis/llama/label_variant.py`.*

The pattern matches the Claude Opus results. Counting Yes answers overstates prevalence by 15--28pp. Within the calibrated features, both MCGrad variants err by at most 0.2pp, while isotonic recalibration misses the document-type shift by 2.5pp and Rogan-Gladen by 6.5pp. Out of support, every covariate-shift correction misses Spanish media by 6--11pp; on Belgian TV, isotonic recalibration is closest.

**Score saturation.** Multicalibrating the unclipped probabilities fails (+15.7pp at baseline): with half the scores numerically at 0 or 1, the logit-space boosting rounds cannot correct them. Clipping restores accurate estimates, and the label variant does not depend on the score distribution at all. More generally, the score distribution depends on the model, its numerical precision and the elicitation method. The guarantee does not depend on which model produces the scores, but score-based variants need scores that are not degenerate. We did not test quantization levels directly; the label variant, which the main text uses, avoids this dependence.



## S3. Empirical results: ACS employment benchmark and detailed tables

As a check with exact ground truth, we estimate employment prevalence from American Community Survey microdata via the *folktables* package. The true rate in any subpopulation is known, and the classifier is an ordinary logistic regression rather than an LLM, so this confirms the correction is not specific to language models or to noisy gold labels. We predict employment from 16 sociodemographic features, training on eight states (2016--2018; approximately 1.5M observations) and calibrating on a held-out set ($n\approx 644{,}000$). Because employment rates vary sharply by age (76% for ages 25--54 versus 17% for 65+), we construct covariate shifts by resampling the test set to be young-skewed, old-skewed, or bimodal, yielding true employment rates from 12.8% to 46.0%; all calibration parameters are fixed across scenarios. We evaluate both on in-distribution states and on six held-out states.

![](images/figure_acs_v5.png){width=100%}

*Figure S1. Absolute prevalence error (percentage points) for the ACS employment benchmark, by method and age-shift scenario, for in-distribution (left) and out-of-distribution (right) states. Marker shape denotes the synthetic age distribution; horizontal lines are per-method means. MCGrad is near-exact across all in-distribution scenarios and degrades only modestly out of distribution; Rogan-Gladen and isotonic regression grow with the age shift, and untuned IPW is unstable on two targets where its weights degenerate; trimming the weights removes both failures.*

The pattern matches the simulation and CAP results (Figure S1; full numbers in Table S2). Rogan-Gladen fails by 12--19pp and SLD comparably; Classify \& Count and isotonic regression show moderate but growing error (up to 8pp); IPW is accurate on six of eight targets ($\le 0.4$pp in-distribution, $\le 2.8$pp out-of-distribution) but fails on the in-distribution young-skewed ($-10.1$pp) and out-of-distribution old-skewed ($-15.5$pp) targets; trimming its weights at the 99.9th percentile removes both failures (Table S2). Multicalibration achieves $\le 0.26$pp error across all in-distribution scenarios, including the bimodal shift, and degrades to 0.87--1.35pp out of distribution, reflecting geographic shift along a dimension the calibration set did not span. Here, unlike in CAP, the classifier's errors vary strongly with a calibrated feature (age), which is why multicalibration improves on isotonic recalibration.

**Why untuned IPW is unstable.** IPW and MCGrad use the same learner (gradient-boosted trees, default settings, no tuning). For IPW it estimates the propensity that an observation belongs to the target rather than the calibration set; the weights are the odds $p/(1-p)$, cross-fitted over five folds. The calibration set ($n\approx 644{,}000$) is about thirty times larger than each target ($n=20{,}000$), so the propensities are small on average, and a few calibration observations placed in near-pure target leaves receive odds thousands of times the mean. On the two failing targets the effective sample size of the weights, $(\sum w)^2/\sum w^2$, falls to 518 (young-skewed) and 2 (out-of-distribution old-skewed), and the estimate is effectively the label of a handful of respondents. IPW can therefore match multicalibration within support, but only with per-target monitoring of the weights and tuning when they degenerate. Trimming the weights at their 99.9th percentile does exactly this and brings the two failing targets within 2.3pp (Table S2). MCGrad needs neither, because it adjusts predictions bounded in $[0,1]$ and averages them over every target observation, so no small set of observations can dominate the estimate, and its boosting rounds are chosen by cross-validated early stopping on the calibration data.

### Table S2: ACS Employment Prevalence Estimation Error

```{=latex}
\begin{center}\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrrrrrr}
\toprule
Setting & Age dist. & True prev. & Raw & CC & RG & PACC & SLD & IPW & \shortstack[r]{IPW\\trim} & Iso. & MCGrad \\
\midrule
In-Dist & Original & 46.0\% & $-0.31$ & $-0.07$ & $+0.26$ & $-0.07$ & $+0.01$ & $-0.38$ & $-0.35$ & $-0.30$ & $-0.26$ \\
 & & & $[-0.6,\,+0.3]$ & $[-0.5,\,+0.4]$ & $[-0.9,\,+0.8]$ & $[-0.9,\,+0.6]$ & $[-0.9,\,+0.6]$ & $[-0.6,\,+0.3]$ & $[-0.6,\,+0.3]$ & $[-0.6,\,+0.3]$ & $[-0.6,\,+0.3]$ \\[2pt]
In-Dist & Young-skewed & 12.8\% & $+1.93$ & $+2.47$ & $-12.82$ & $-12.82$ & $-12.82$ & $-10.12$ & $-0.06$ & $+2.04$ & $-0.11$ \\
 & & & $[+1.7,\,+2.3]$ & $[+2.2,\,+2.9]$ & $[-13.5,\,-12.5]$ & $[-13.5,\,-12.5]$ & $[-13.1,\,-12.2]$ & $[-13.3,\,+8.6]$ & $[+1.8,\,+2.4]$ & $[-0.2,\,+0.4]$ & $[-0.3,\,+0.2]$ \\[2pt]
In-Dist & Old-skewed & 16.8\% & $+7.23$ & $-6.62$ & $-16.77$ & $-16.77$ & $-16.76$ & $+0.24$ & $+0.42$ & $+6.65$ & $+0.22$ \\
 & & & $[+6.8,\,+7.5]$ & $[-7.3,\,-6.4]$ & $[-17.4,\,-16.4]$ & $[-17.4,\,-16.4]$ & $[-17.4,\,-16.4]$ & $[-17.1,\,+50.0]$ & $[+6.2,\,+7.0]$ & $[-0.0,\,+0.7]$ & $[-0.3,\,+0.4]$ \\[2pt]
In-Dist & Bimodal & 21.1\% & $+4.57$ & $-1.50$ & $-18.62$ & $-19.97$ & $-16.79$ & $+0.35$ & $+0.38$ & $+4.33$ & $+0.12$ \\
 & & & $[+4.2,\,+4.8]$ & $[-1.9,\,-1.2]$ & $[-19.2,\,-18.1]$ & $[-20.5,\,-19.4]$ & $[-17.6,\,-16.4]$ & $[-0.1,\,+0.5]$ & $[+3.9,\,+4.6]$ & $[-0.0,\,+0.6]$ & $[-0.3,\,+0.3]$ \\[2pt]
OOD & Original & 45.1\% & $+1.15$ & $+1.40$ & $+2.12$ & $+2.13$ & $+2.25$ & $+1.38$ & $+1.46$ & $+1.17$ & $+1.35$ \\
 & & & $[+0.8,\,+1.8]$ & $[+1.1,\,+2.3]$ & $[+1.6,\,+3.3]$ & $[+1.3,\,+2.9]$ & $[+1.4,\,+3.0]$ & $[+0.8,\,+1.8]$ & $[+0.8,\,+1.8]$ & $[+0.9,\,+1.9]$ & $[+1.0,\,+1.9]$ \\[2pt]
OOD & Young-skewed & 13.0\% & $+2.93$ & $+3.73$ & $-12.96$ & $-12.96$ & $-12.39$ & $-2.80$ & $+1.04$ & $+3.08$ & $+0.87$ \\
 & & & $[+2.5,\,+3.1]$ & $[+3.5,\,+4.1]$ & $[-13.3,\,-12.7]$ & $[-13.3,\,-12.7]$ & $[-12.8,\,-11.9]$ & $[-13.2,\,+42.7]$ & $[+2.7,\,+3.2]$ & $[+0.7,\,+1.3]$ & $[+0.5,\,+1.0]$ \\[2pt]
OOD & Old-skewed & 16.0\% & $+8.47$ & $-5.64$ & $-15.97$ & $-15.97$ & $-15.97$ & $-15.45$ & $+2.28$ & $+7.91$ & $+1.01$ \\
 & & & $[+7.9,\,+8.7]$ & $[-6.1,\,-5.1]$ & $[-16.6,\,-15.5]$ & $[-16.6,\,-15.5]$ & $[-16.6,\,-15.5]$ & $[-16.2,\,+75.6]$ & $[+7.4,\,+8.2]$ & $[+1.7,\,+2.7]$ & $[+0.6,\,+1.4]$ \\[2pt]
OOD & Bimodal & 20.8\% & $+5.91$ & $+0.09$ & $-16.14$ & $-17.27$ & $-15.63$ & $+1.39$ & $+1.67$ & $+5.69$ & $+1.13$ \\
 & & & $[+5.5,\,+6.2]$ & $[-0.6,\,+0.3]$ & $[-17.3,\,-15.9]$ & $[-18.1,\,-16.8]$ & $[-16.4,\,-15.2]$ & $[+1.0,\,+1.6]$ & $[+5.4,\,+6.0]$ & $[+1.3,\,+2.0]$ & $[+0.9,\,+1.4]$ \\[2pt]
\bottomrule
\end{tabular}}
\end{center}
```

*Prevalence estimation error in percentage points (pp) under synthetic age distribution shift. Raw = uncalibrated averaging, CC = Classify & Count, RG = Rogan-Gladen, IPW = importance-weighted prevalence estimation (cross-fitted default LightGBM propensity model on all 16 features), IPW trim = the same with weights capped at their 99.9th percentile among calibration units, Iso. = Isotonic regression. Brackets: 95% percentile intervals from 50 bootstrap replicates (Section S1.9).*





### Table S3: CAP Law & Crime Prevalence Estimation Error (Claude Opus 4.6)

```{=latex}
\begin{center}\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrrrrr}
\toprule
Scenario & Shift type & True prev. & CC & RG & SLD & IPW & \shortstack[r]{IPW\\trim} & Iso. & \shortstack[r]{MC\\(label)} & \shortstack[r]{MC\\(score)} \\
\midrule
Baseline & None & 8.1\% & $+9.6$ & $-0.2$ & $+0.3$ & $+0.1$ & $+0.1$ & $+0.1$ & $-0.3$ & $+0.2$ \\
 & & & $[+8.3,\,+10.6]$ & $[-2.0,\,+1.1]$ & $[-1.2,\,+0.9]$ & $[-1.0,\,+1.0]$ & $[-1.1,\,+0.9]$ & $[-0.8,\,+0.6]$ & $[-1.7,\,+0.3]$ & $[-0.6,\,+0.8]$ \\[2pt]
Country shift & Within-cal. & 8.9\% & $+9.3$ & $-0.3$ & $+0.8$ & $-0.5$ & $-0.5$ & $+0.1$ & $-0.7$ & $-0.4$ \\
 & & & $[+7.9,\,+10.4]$ & $[-2.3,\,+1.1]$ & $[-0.7,\,+1.7]$ & $[-1.3,\,+1.3]$ & $[-1.6,\,+1.4]$ & $[-0.8,\,+0.9]$ & $[-1.9,\,+0.3]$ & $[-1.1,\,+0.7]$ \\[2pt]
Doc-type shift & Within-cal. & 6.8\% & $+11.2$ & $+1.4$ & $-0.0$ & $-0.3$ & $-0.3$ & $+0.5$ & $-0.2$ & $+0.1$ \\
 & & & $[+10.1,\,+13.0]$ & $[-0.2,\,+3.7]$ & $[-1.2,\,+0.9]$ & $[-1.2,\,+1.0]$ & $[-1.0,\,+0.9]$ & $[-0.1,\,+1.4]$ & $[-1.0,\,+0.9]$ & $[-0.3,\,+1.1]$ \\[2pt]
Spain media & OOD doc type & 19.5\% & $+13.1$ & $+7.0$ & $+0.4$ & $-11.9$ & $-11.9$ & $-5.8$ & $-9.8$ & $-8.0$ \\
 & & & $[+12.1,\,+14.2]$ & $[+5.6,\,+8.7]$ & $[-1.1,\,+1.8]$ & $[-13.1,\,-10.2]$ & $[-12.9,\,-10.3]$ & $[-6.8,\,-4.7]$ & $[-11.9,\,-3.7]$ & $[-9.7,\,-5.6]$ \\[2pt]
Belgium TV & OOD doc type & 11.1\% & $+11.8$ & $+3.3$ & $+5.4$ & $-2.3$ & $-2.3$ & $+2.3$ & $-1.0$ & $+1.4$ \\
 & & & $[+10.9,\,+12.6]$ & $[+2.0,\,+4.6]$ & $[+4.5,\,+6.3]$ & $[-3.5,\,-1.4]$ & $[-3.4,\,-1.2]$ & $[+1.6,\,+2.9]$ & $[-3.2,\,+1.2]$ & $[+0.4,\,+2.6]$ \\[2pt]
\bottomrule
\end{tabular}}
\end{center}
```

*CC = Classify & Count (fraction of Yes labels); RG = Rogan-Gladen adjustment on binary labels; SLD = Saerens-Latinne-Decaestecker (label shift, applied to isotonic-recalibrated probability scores); IPW = importance-weighted estimation (target-specific density ratio from a cross-fitted gradient-boosted propensity model); IPW trim = the same with weights capped at their 99.9th percentile (intervals from 100 replicates); Iso. = isotonic regression on probability scores; MC (label) = MCGrad on the Yes/No label, initialized at the calibration-sample frequency of the positive class given the label (Section S1.7); MC (score) = MCGrad on probability scores. Classifications from the Message Batches API run (Section S1.9), 29,998 documents. Brackets: 95% percentile intervals from 500 bootstrap replicates (Section S1.9).*

## S4. Simulation: Design and RMSE

**Design.** Each observation has a binary feature $X\in\{0,1\}$ and a continuous signal $U\sim N(0,1)$ independent of $X$. The outcome follows $P(Y=1\mid X,U)=\sigma(a_X+1.5\,U)$ with $a_0=-2$ and $a_1=1.5$, so $P(Y=1\mid X=0)\approx0.19$ and $P(Y=1\mid X=1)\approx0.75$; this relationship is the same in every population, and only $P(X)$ shifts. The classifier's score is $\sigma(a_X+1.5\,U+\delta_X)$ with $\delta_0=0.8$ and $\delta_1=0$: it is calibrated for $X=1$ observations and overstates the probability for $X=0$ observations. Each run draws a labeled calibration sample of 10,000 observations at $P(X=0)=0.5$, fits every estimator once, and applies it to fresh unlabeled targets of 10,000 observations on a grid of 20 values of $P(X=0)$ between 0.01 and 0.99. Classify \& Count is evaluated at the default 0.5 threshold and at the threshold that reproduces the calibration prevalence; Rogan-Gladen uses 0.5 (Section S1). We report averages over 50 runs (`simulation/helpers.py`).

**RMSE.** The main-text simulation (Figure 1) reports bias across the shift gradient. Here we add the root mean squared error for Classify \& Count at the 0.5 threshold, Rogan-Gladen, isotonic recalibration, and MCGrad.

![](images/figure_sim_rmse.png){width=100%}

*Figure S2: Root mean squared error (RMSE) under covariate shift for Classify \& Count at the 0.5 threshold, Rogan-Gladen, isotonic recalibration, and MCGrad, averaged over 50 simulation runs. RMSE closely tracks absolute bias for all methods, confirming that variance is small relative to bias at this sample size. MCGrad has the lowest RMSE once the target departs from the calibration distribution.*

## S5. Simulation: All Methods

![](images/figure_sim_lineplot_all.png){width=100%}

*Figure S3: Simulation bias curves for all seven methods (uncalibrated averaging, Classify \& Count, Rogan-Gladen, PACC, SLD/EMQ, isotonic recalibration, MCGrad). Rogan-Gladen and PACC fail badly under shift: at the most extreme shift Rogan-Gladen passes $-100\%$ (a negative prevalence) and PACC, truncated to $[0,1]$, sits at the $-100\%$ floor. SLD, run on isotonic-recalibrated scores, is unbiased at the calibration distribution but tracks Rogan-Gladen under shift (about $+32\%$ and $-98\%$ at the two extremes), because it attributes the change in the score distribution to a change in the class prior. Isotonic recalibration is unbiased at the calibration distribution and drifts to about $+19\%$ at the most extreme shift. MCGrad stays within about 2\% throughout.*

## S6. Claude Opus Score Distribution

![](images/figure_cap_score_distribution.png){width=100%}

*Figure S4: Claude Opus 4.6 P(Yes) score distribution by label across six CAP sub-populations. Scores are well-separated (mean 0.78 for positives vs. 0.15 for negatives) with 33 unique values and no boundary mass (range 0.01--0.99).*

For reference, the discrimination figures reported in the main text are tabulated here. Pooled over the four in-distribution sub-populations, AUC is 0.900 for the binary (Yes/No) condition and 0.966 for the probability-score condition (0.886 and 0.954 over all six); per-language AUCs of the probability scores range from 0.937 to 0.965. Accuracy of the Yes/No labels is 0.874. The probability-score condition has 33 unique values (this figure). All discrimination metrics are computed against the CAP expert codes as the gold standard.

## S7. Relationship to the ReadMe Family of Quantifiers

The political-science quantification literature is anchored by ReadMe [@hopkinsking2010nonparametric] and its successor ReadMe2 [@jerzakkingstrezhnev2023improved], which estimate category proportions directly from document-feature distributions without per-document classification. Classic ReadMe, like the Saerens-Latinne-Decaestecker (SLD) algorithm [@saerens2002adjusting] we report in Tables S2--S3 and many of the quantifiers surveyed by @gonzalez2017review, assumes *label shift*: the class-conditional feature distribution $P(X \mid Y)$ is stable across the labeled and target sets while the class prior $P(Y)$ may change. ReadMe2 relaxes this by choosing feature summaries that are more stable between labeled and target sets; we do not analyze its identifying restriction formally here, and like the others it is estimated for a given labeled/target pair.

The regime studied in the main text is the opposite: *covariate shift*, where $P(X)$ changes across populations while $P(Y\mid X)$ is stable. Which assumption fits is sometimes argued from causal direction [@scholkopf2012causal]. If the category causes the features, as a topic arguably causes the words used to discuss it, then $P(X\mid Y)$ is the stable part and label shift is the natural model. If the features cause the category, $P(Y\mid X)$ is stable and covariate shift is natural. For measurement, what matters more is how the target differs from the source. When the target is formed by selecting on features (a different country, venue, period, or document type, or a corpus that simply contains more of one kind of document), the chance that a given document belongs to the category does not change, so $P(Y\mid X)$ is stable whatever the causal direction. The within-category feature distribution does change, because the mix of documents within each category changes: a law-and-crime document from a corpus heavy in Belgian TV reads differently from one in a corpus of US bills. The label-shift identity that ReadMe solves is then misspecified. Label shift is the better model when the target differs only in how common the category is, for example when more law-and-crime events occur but each is written about the same way.

We test this directly by benchmarking ReadMe on the CAP corpora, using the same calibration set and shift scenarios as Table S3. We implement the Hopkins-King estimator (binary word-presence features summarized over 300 random feature subsets of size 15; `cap_analysis/readme_baseline.py`). It is classifier-free: it uses the document text and the calibration labels, not the LLM's outputs.

| Scenario | Shift | True | ReadMe |
|---|---|---|---|
| Baseline | none | 8.1% | +2.5 |
| Country shift | within-cal. | 8.9% | +61.4 |
| Doc-type shift | within-cal. | 6.8% | +8.7 |
| Spain media | OOD doc type | 19.5% | +10.7 |
| Belgium TV | OOD doc type | 11.1% | +18.5 |

*Table S4: ReadMe prevalence-estimation error (pp) on the CAP corpora; same calibration set and scenarios as Table S3. For comparison, MCGrad (Table S3) errs by at most 0.7pp within the calibrated features and by up to 9.8pp out of support.*

ReadMe is close to the truth only without shift (+2.5pp at baseline) and is inaccurate under every shift: it misses the within-calibration country shift by more than 60pp and the out-of-support targets by 11--19pp. The component estimates are also unstable: across the 300 random feature subsets, the standard deviation of the subset-level estimates is 13pp at baseline and 34--45pp under shift. This is the dispersion of the components, not the uncertainty of their average. The mechanism is interpretable: ReadMe's binary word-presence profiles are sensitive to document length, so when the target's mean feature density departs from the calibration set's (long Belgian newspaper documents activate roughly twice as many features as the calibration average; short Spanish-media and Belgian-TV snippets far fewer), the within-class feature distribution shifts and the label-shift identity breaks. This is the covariate-shift failure the theory predicts, shown directly for the best-known political-science quantifier rather than inferred from SLD.

ReadMe2 [@jerzakkingstrezhnev2023improved] refines the feature summary (word-vector "vector summaries" and a learned matched projection) but still infers proportions from category-conditional feature summaries estimated on the labeled set; whether its identifying restriction holds under the covariate shift studied here has not been established. We do not evaluate it here: a faithful evaluation requires its `undergrad` vector-summary features, which are not available for this multilingual corpus.

## S8. Calibration Diagnostics

Table S5 reports calibration before and after MCGrad for every analysis, on held-out data only: the in-distribution test split and, for ACS and CAP, the out-of-distribution sets. ECCE is the estimated cumulative calibration error of @arrieta2022metrics, the range of the running sum of label-minus-score differences over observations sorted by score; we report it in percentage points and in units of its standard deviation under perfect calibration ($\sigma$). MCE [@guy2025measuring] is the largest ECCE $\sigma$ over subgroups formed from the features MCGrad uses, up to three-way intersections (default `mcgrad.metrics` settings); its absolute value rescales that maximum by the global standard deviation. The pre-calibration score is the classifier or LLM score, except for CAP Opus binary, where MCGrad's input is the calibration-sample frequency of the positive class given the LLM label (Section S1.7), and the label also enters as a feature.

Within the calibration distribution, MCGrad brings global ECCE to 1.0--2.0$\sigma$ in every analysis, consistent with perfect calibration, and the worst subgroup to at most 0.81pp. The ACS in-distribution MCE of 6.5$\sigma$ corresponds to 0.23pp and is detectable only because the test set has about 920,000 observations. Out of distribution, calibration degrades in line with the prevalence error in Tables S1--S3. Because the running sum ends at the mean label-minus-score difference, ECCE bounds the absolute error of the averaged prediction, and the post-calibration ECCE on the out-of-distribution sets  is close to the corresponding MCGrad error. For the Opus label variant on Spain media and for the ACS held-out states, MCGrad makes global calibration worse (5.48 to 9.77pp and 1.25 to 1.45pp).

| Analysis | Evaluation set | ECCE (pp) | ECCE $\sigma$ | MCE (pp) | MCE $\sigma$ |
|---|---|---|---|---|---|
| Simulation | In-dist. test | 5.78 → 0.71 | 15.1 → 2.0 | 7.67 → 0.71 | 20.1 → 2.0 |
| ACS | In-dist. test | 0.85 → 0.06 | 22.0 → 1.6 | 3.46 → 0.23 | 89.2 → 6.5 |
| ACS | OOD states | 1.25 → 1.45 | 57.0 → 71.4 | 3.75 → 1.46 | 170.8 → 71.9 |
| Opus, binary | In-dist. test | 0.43 → 0.32 | 1.6 → 1.2 | 2.13 → 0.81 | 7.8 → 3.2 |
| Opus, binary | Spain media | 5.48 → 9.77 | 13.3 → 26.1 | 9.29 → 12.20 | 22.6 → 32.6 |
| Opus, binary | Belgium TV | 1.57 → 1.42 | 4.5 → 4.0 | 1.66 → 1.50 | 4.7 → 4.3 |
| Opus, scores | In-dist. test | 10.95 → 0.39 | 30.6 → 1.8 | 10.95 → 0.65 | 30.6 → 3.0 |
| Opus, scores | Spain media | 8.41 → 8.06 | 18.8 → 25.1 | 8.41 → 8.06 | 18.8 → 25.1 |
| Opus, scores | Belgium TV | 12.01 → 1.50 | 32.2 → 5.3 | 12.01 → 1.54 | 32.2 → 5.5 |

*Table S5: Calibration before → after MCGrad on held-out data; Opus rows are the CAP analysis. ECCE = estimated cumulative calibration error [@arrieta2022metrics]; MCE = multicalibration error, the maximum ECCE over feature-defined subgroups [@guy2025measuring]; pp = percentage points; $\sigma$ = standard deviations under perfect calibration. Simulation: one calibration and one evaluation sample of 10,000 at $P(X=0)=0.5$, subgroups on $X$. ACS subgroups on all 16 features; CAP subgroups on country, document type, party, decade, and text length, plus the LLM label for the binary variant. Produced by the run scripts (`paper/images/*_calibration.json`).*


## S9. Calibration Sample Size

To show how many labels the correction needs, we refit every estimator on random subsets of the calibration set of 250, 500, 1,000, 2,000 and 4,000 labeled observations (stratified by sub-population in CAP), 50 times each, and evaluate on the same targets as Tables S2--S3.

![](images/figure_learning_curve.png){width=100%}

*Figure S5: Absolute prevalence error against calibration sample size. Solid lines: mean over 50 subsamples and the scenarios in each panel; dashed lines: 90th percentile. CAP uses the clean Opus classifications; MCGrad (label) is initialized at the label-conditional frequency (Section S1.7).*

| Data | Targets | Method | 250 | 500 | 1,000 | 2,000 | 4,000 | full |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| CAP | within | MCGrad (label) | 1.26 | 1.10 | 0.99 | 0.85 | 0.76 | 0.42 |
| | | MCGrad (score) | 9.17 | 0.83 | 0.50 | 0.46 | 0.37 | 0.21 |
| | | isotonic | 0.89 | 0.78 | 0.53 | 0.45 | 0.36 | 0.24 |
| | OOD | MCGrad (label) | 3.19 | 4.10 | 4.21 | 4.60 | 5.07 | 5.41 |
| | | isotonic | 4.17 | 4.03 | 4.05 | 4.04 | 4.03 | 4.06 |
| ACS | within | MCGrad | 3.59 | 2.85 | 1.14 | 0.86 | 0.42$^a$ | 0.17 |
| | | isotonic | 3.19 | 2.98 | 3.44 | 3.34 | 3.32$^a$ | 3.33 |
| | OOD | MCGrad | 4.66 | 3.68 | 1.90 | 1.67 | 1.22$^a$ | 1.06 |
| | | isotonic | 4.17 | 3.84 | 4.48 | 4.40 | 4.45$^a$ | 4.44 |

*Table S6: Mean absolute prevalence error (pp). Full = 13,399 (CAP) and 100,000 (ACS, a subsample of the calibration set). $^a$ACS at 5,000.*

In ACS, where the classifier's errors vary strongly with age, MCGrad improves on isotonic recalibration from about 1,000 labels and the gap widens with more labels. In CAP, where the LLM's errors vary little with the metadata, isotonic recalibration is as accurate as MCGrad at every size. Out of support in CAP, MCGrad on the label becomes slightly less accurate with more labels, as additional boosting rounds fit corrections that do not transfer to the unseen document types. With small samples, early stopping often selects no boosting rounds (12\% of fits for the score variant at $n=250$); the score variant then returns the raw scores, which are biased by about 9pp, which explains its error at $n=250$. The label variant then returns the label-conditional frequency, which is accurate within support. We recommend calibration samples in the low thousands and, with only a few hundred labels, a single recalibration.

## S10. Temporal Shift

**CAP.** We calibrate on documents from before 2005 in the four calibration sub-populations (the Belgian corpora begin around 2000) and apply every estimator to documents from 2005 onward, with decade as a feature as in the main analysis. Pre-2005 documents not used for calibration serve as an in-period reference.

| Target | n | True | CC | RG | IPW | Iso. | MC (label) | MC (score) |
|---|---|---|---|---|---|---|---|---|
| Pre-2005 hold-out (reference) | 4,450 | 7.6% | +10.1 | -0.4 | +0.1 | -0.1 [-0.7, +0.3] | -0.3 [-1.2, +0.2] | -0.2 [-0.9, +0.1] |
| 2005 and later, pooled | 6,524 | 9.0% | +8.4 | -2.2 | +0.5 | +0.1 [-0.5, +0.7] | -0.6 [-1.8, +0.4] | +0.5 [-0.2, +1.3] |
| 2005--2009 | 4,744 | 9.4% | +8.6 | -1.8 | +0.4 | +0.3 [-0.3, +1.0] | -0.8 [-2.1, +0.6] | +0.6 [-0.3, +1.6] |
| 2010--2018 | 1,780 | 7.8% | +7.9 | -3.2 | -0.1 | -0.4 [-1.2, +0.3] | -0.1 [-1.9, +1.0] | +0.4 [-0.9, +1.3] |
| Denmark questions, 2005--09 | 946 | 8.9% | +7.3 | -3.6 | -0.9 | -1.0 [-2.0, +0.0] | -1.8 [-5.4, +0.1] | -1.1 [-3.4, +0.9] |
| Denmark questions, 2010--18 | 580 | 5.7% | +8.4 | -3.0 | +1.9 | +0.3 [-0.7, +1.6] | +0.9 [-3.1, +2.6] | +0.6 [-1.3, +2.8] |
| Spain questions, 2005--09 | 929 | 13.8% | +5.9 | -4.0 | +3.3 | -2.8 [-4.3, -1.6] | -3.1 [-5.5, +1.0] | -1.4 [-3.1, -0.0] |
| Spain questions, 2010--18 | 889 | 10.9% | +6.4 | -4.2 | -3.3 | -1.7 [-3.4, -0.6] | -2.1 [-4.1, +0.7] | -0.4 [-2.4, +1.2] |
| US bills, 2005--09 | 339 | 4.4% | +6.2 | -4.4 | +1.0 | +0.8 [-1.0, +2.4] | +0.6 [-2.4, +3.4] | +0.7 [-1.2, +2.8] |
| US bills, 2010--18 | 311 | 2.6% | +10.9 | -0.7 | +5.1 | +2.1 [+0.2, +3.9] | +3.5 [-0.2, +6.9] | +2.2 [+0.3, +4.4] |
| Belgium newspaper, 2005--09 | 2,530 | 8.7% | +10.4 | +0.3 | -0.9 | +1.8 [+0.9, +2.6] | +0.2 [-1.2, +2.3] | +2.0 [+0.6, +3.4] |
| Spain media, 2005 and later | 2,167 | 17.8% | +13.3 | +6.5 | -8.8 | -5.4 [-6.5, -4.2] | -5.9 [-9.1, +8.9] | -5.9 [-8.5, -3.1] |
| Belgium TV, 2005 and later | 2,560 | 11.2% | +12.2 | +3.3 | -2.7 | +2.7 [+1.8, +3.4] | +0.2 [-3.2, +7.4] | +3.1 [+1.1, +4.8] |

*Table S7: CAP prevalence error (pp) when calibrating on documents before 2005. Brackets: 95% bootstrap intervals (`cap_analysis/opus/temporal.py`).*

Pooled over sub-populations, every calibration method stays within about one point in later periods, including the 2010s, for which there are no calibration data; a boosted-tree correction holds the last calibrated decade's correction for later decades. Within individual sub-populations and periods, all calibration methods err by up to about 3.5pp. Without the decade feature, MCGrad's pooled error grows from $-0.6$ to $-1.4$pp. The relation between the LLM's answers and the expert codes changes after 2005: a logistic regression of the expert code on sub-population, LLM answer and their interactions with a post-2005 indicator rejects stability (likelihood-ratio statistic 16.6, 4 df, $p=.002$). A correction reused over time should therefore be checked against labels from recent periods.

**ACS.** We fit the classifier and every correction on 2016--2018 data, as in the main analysis, and apply them to the 2019 and 2021--2023 one-year files (2020 was not released as a standard one-year file); `RELP` is recoded from `RELSHIPP` from 2019.

| Year | States | True | CC | RG | IPW | Iso. | MCGrad |
|---|---|---|---|---|---|---|---|
| 2016--18 (ref.) | training states, test split | 45.4% | -0.0 | -0.0 | -0.1 | -0.0 | -0.0 |
| 2016--18 (ref.) | held-out states | 44.9% | +1.6 | +2.4 | +1.4 | +1.3 | +1.4 |
| 2019 | training states | 46.1% | -1.1 | -1.4 | -0.8 | -0.7 | -0.9 |
| 2019 | held-out states | 46.0% | +0.4 | +1.0 | +0.3 | +0.3 | +0.3 |
| 2021 | training states | 44.1% | -0.0 | -0.9 | +0.6 | +0.8 | +0.5 |
| 2021 | held-out states | 43.8% | +1.7 | +1.7 | +2.3 | +2.1 | +2.2 |
| 2022 | training states | 45.4% | -1.4 | -2.3 | -0.7 | -0.5 | -0.9 |
| 2022 | held-out states | 45.2% | -0.3 | -0.6 | +0.6 | +0.4 | +0.5 |
| 2023 | training states | 45.8% | -1.9 | -2.8 | -1.2 | -0.8 | -1.3 |
| 2023 | held-out states | 45.4% | -0.7 | -1.1 | +0.4 | +0.2 | +0.1 |

*Table S8: ACS employment prevalence error (pp) in later years (`acs_analysis/temporal.py`).*

All methods err by up to about 2pp, and their errors move together across years (negative in 2019, positive in 2021, negative in 2022--2023 in the training states). Because the errors are shared by methods that adjust for the features and methods that do not, they reflect a change in employment given the features, which no correction fitted on earlier data can remove.

## S11. Fine-Tuned Classifier

To check that the correction is not specific to prompted LLMs, we fine-tuned a multilingual encoder, XLM-RoBERTa-base [@conneau2020unsupervised], to classify Law \& Crime. The training data are 20,000 documents (5,000 per sub-population) from the four calibration sub-populations of the full CAP corpora, excluding every document in the 30,000-document evaluation sample (matched on identifier and text); 10\% are held out for early stopping. We trained for one epoch (batch size 16, learning rate $2\times10^{-5}$, maximum length 256 tokens) and kept the checkpoint with the lowest validation loss. The fine-tuned model's probability is used as the score, and its thresholded label (at 0.5) as the label; everything else is as in Table S3 (`cap_analysis/finetuned/finetune_xlmr.py`).

On the evaluation sample the model reaches AUC 0.912 and accuracy 0.933; AUC by sub-population ranges from 0.83 (Spanish media) to 0.96 (Spanish questions). Unlike the LLM, it understates prevalence in every sub-population.

| Scenario | CC | RG | SLD | IPW | Iso. | MC (label) | MC (score) |
|---|---|---|---|---|---|---|---|
| Baseline | -1.6 [-2.7, -1.1] | +0.3 [-1.4, +1.2] | -0.1 [-1.4, +0.6] | +0.1 [-1.1, +1.0] | -0.1 [-1.0, +0.4] | -0.0 [-0.9, +0.7] | -0.2 [-1.1, +0.4] |
| Country shift | -2.4 [-3.3, -1.5] | -0.4 [-1.9, +0.8] | +1.9 [-0.2, +3.0] | -0.3 [-1.3, +1.3] | +0.4 [-0.6, +1.2] | -0.6 [-1.6, +0.6] | -0.5 [-1.5, +0.3] |
| Doc-type shift | -1.8 [-2.1, -0.6] | -0.8 [-1.5, +0.9] | -1.6 [-2.4, -0.5] | -0.3 [-1.3, +1.0] | -0.5 [-1.0, +0.4] | -0.3 [-0.4, +1.4] | -0.2 [-0.8, +0.7] |
| Spain media | -7.4 [-8.5, -6.3] | -1.7 [-3.4, +0.1] | +3.0 [+1.0, +4.9] | -11.8 [-13.0, -10.4] | -5.4 [-6.6, -4.4] | -8.4 [-9.0, -5.9] | -5.4 [-7.7, -4.6] |
| Belgium TV | -3.1 [-3.8, -2.3] | -0.1 [-1.1, +1.2] | +6.9 [+4.8, +9.4] | -2.4 [-3.5, -1.4] | +0.4 [-0.4, +1.2] | -1.5 [-2.9, -0.8] | +0.3 [-1.7, +1.0] |

*Table S9: CAP prevalence error (pp) with the fine-tuned XLM-RoBERTa classifier. Brackets: 95% intervals from 500 bootstrap replicates.*

The pattern matches the LLM's. Classify \& Count is biased, by less than with the LLM because the fine-tuned model was trained on data from the same corpora. Within the calibrated features, every calibration method's interval includes zero. Out of support, the covariate-shift corrections miss Spanish media by 5--12pp.



# References
