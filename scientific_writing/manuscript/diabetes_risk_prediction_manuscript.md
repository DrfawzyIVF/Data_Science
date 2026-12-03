# Predicting Diabetes Status from Behavioral Risk Factor Surveillance Indicators: A Cross-Sectional Machine-Learning Analysis of the 2015 BRFSS Balanced Cohort

**Authors:** Data Science Working Group  
**Affiliation:** Independent analysis of publicly available CDC BRFSS–derived data  
**Correspondence:** Repository `DrfawzyIVF/Data_Science`  
**Date:** 3 December 2026 (Africa/Cairo)

---

## Abstract

**Background.** Type 2 diabetes remains a major public-health burden. Population surveys such as the Behavioral Risk Factor Surveillance System (BRFSS) capture cardiometabolic, lifestyle, and socioeconomic indicators that may support risk stratification.

**Objective.** To characterize associations between BRFSS health indicators and binary diabetes status, and to compare supervised classifiers for predicting diabetes in a balanced 50/50 cohort.

**Methods.** We analyzed 70,692 adults from the publicly released *Diabetes Binary 50/50 Split Health Indicators* BRFSS 2015 dataset (21 predictors; equal diabetes / non-diabetes classes). Group comparisons used Welch *t*-tests and χ² tests with unadjusted odds ratios (ORs). Logistic regression, random forest, and gradient boosting models were trained on an 80/20 stratified split with 5-fold cross-validated ROC-AUC on the training set and final evaluation on the held-out test set.

**Results.** Poorer self-rated general health (Cohen’s *d* = 0.89), higher BMI (*d* = 0.61), older age category (*d* = 0.58), hypertension (unadjusted OR 5.09, 95% CI 4.93–5.26), difficulty walking (OR 3.81), and prior heart disease or myocardial infarction (OR 3.66) showed the strongest crude associations. Gradient boosting achieved the highest discrimination (test AUC 0.830; accuracy 0.753; recall 0.795), followed by random forest (AUC 0.828) and logistic regression (AUC 0.823). Tree-based importance ranked general health, high blood pressure, BMI, age, and high cholesterol as dominant predictors.

**Conclusions.** Readily collected survey indicators discriminate diabetes status with good performance in this balanced cohort. Findings are associational, not causal, and the artificial 50/50 class balance limits direct prevalence inference. Models may aid educational risk communication and feature prioritization rather than clinical diagnosis.

**Keywords:** diabetes mellitus; BRFSS; machine learning; risk prediction; cardiometabolic health; scientific writing

---

## 1. Introduction

Diabetes mellitus affects hundreds of millions of adults worldwide and drives cardiovascular, renal, and neurologic complications. Early identification of high-risk individuals using routinely collected survey data can complement clinical screening, especially in resource-constrained settings.

The U.S. Centers for Disease Control and Prevention (CDC) Behavioral Risk Factor Surveillance System (BRFSS) is a large telephone survey of health behaviors and chronic conditions. Curated releases derived from BRFSS 2015 provide a binary diabetes outcome together with blood-pressure and cholesterol status, body mass index (BMI), smoking, physical activity, diet proxies, healthcare access, self-rated health, and sociodemographic covariates.

Prior work has shown that hypertension, adiposity, age, and cardiometabolic comorbidity cluster with diabetes. Less clear—within a single balanced analytic frame—is how classical regression and modern ensemble learners compare when the outcome prevalence is fixed at 50% by design. A balanced design improves learning of minority-class boundaries for educational machine-learning exercises but changes the interpretation of positive predictive value relative to the true population prevalence.

This study therefore had three aims: (1) quantify unadjusted and multivariable associations between BRFSS indicators and diabetes status; (2) compare logistic regression, random forest, and gradient boosting on discrimination, calibration-related scores, and class-wise metrics; and (3) report a reproducible scientific manuscript, figures, and analysis pipeline suitable for teaching and iterative refinement.

---

## 2. Methods

### 2.1 Data source and cohort

We used the file `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` (n = 70,692). The outcome `Diabetes_binary` equals 1 for respondents reporting diabetes (or, in the curated release, diabetes / prediabetes coded to the binary target as provided) and 0 otherwise, with exact 1:1 balancing (35,346 per class). Twenty-one predictors were available (Table 1). There were no missing values in the analytic file.

**Table 1. Analytic variables**

| Domain | Variables |
| --- | --- |
| Outcome | `Diabetes_binary` |
| Cardiometabolic | `HighBP`, `HighChol`, `CholCheck`, `BMI`, `Stroke`, `HeartDiseaseorAttack` |
| Behavior | `Smoker`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump` |
| Access | `AnyHealthcare`, `NoDocbcCost` |
| Health status | `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk` |
| Demographics | `Sex`, `Age`, `Education`, `Income` |

Age, education, income, and general/mental/physical health use BRFSS ordinal coding (e.g., Age categories 1–13; GenHlth 1 = excellent to 5 = poor). Binary predictors are 0/1 indicators as in the curated release.

### 2.2 Statistical analysis

Continuous and ordinal predictors were summarized as mean ± SD by diabetes status and compared with Welch’s *t*-tests; effect size was Cohen’s *d*. Binary predictors were summarized with diabetes prevalence among exposed vs unexposed adults; associations used χ² tests and unadjusted ORs with Haldane–Anscombe 0.5 continuity correction and Wald 95% confidence intervals on the log-OR scale. Pearson correlations with the outcome were computed for ranking.

### 2.3 Predictive modeling

Data were split 80%/20% with stratification on the outcome (random seed 42). Three classifiers were fit:

1. **L2-regularized logistic regression** after z-score standardization.  
2. **Random forest** (300 trees, max depth 12, min leaf size 5).  
3. **Gradient boosting** (200 trees, max depth 3, learning rate 0.08).

Discrimination on the training partition used 5-fold stratified cross-validated ROC-AUC. Final metrics on the test set included AUC, accuracy, precision, recall, F1, Brier score, and the confusion matrix at a 0.5 probability threshold. Feature importance used mean decrease in impurity for tree models and exponentiated standardized coefficients (odds ratios per SD) for logistic regression. Calibration of the best model was inspected with a 10-bin reliability diagram.

### 2.4 Software and reproducibility

Analyses were implemented in Python 3 with pandas, NumPy, SciPy, scikit-learn, Matplotlib, and seaborn. The script `scientific_writing/run_analysis.py` regenerates `analysis_results.json` and all figures under `scientific_writing/figures/`.

### 2.5 Ethics

This secondary analysis uses a de-identified public dataset. No human-subjects protocol was required for the present computational work.

---

## 3. Results

### 3.1 Cohort profile

The analytic sample comprised 70,692 adults with exact balance on diabetes status. Mean BMI was higher among those with diabetes (31.94 ± 7.36) than without (27.77 ± 6.19; *d* = 0.61, *p* < 0.001). Self-rated general health was substantially worse in the diabetes group (3.29 ± 1.01 vs 2.38 ± 1.02; *d* = 0.89). Age category, days of poor physical health, and lower income/education also differed in the expected directions (Table 2).

**Table 2. Continuous / ordinal predictors by diabetes status**

| Variable | No diabetes mean (SD) | Diabetes mean (SD) | Cohen’s *d* | *p* |
| --- | ---: | ---: | ---: | ---: |
| BMI | 27.77 (6.19) | 31.94 (7.36) | 0.61 | <0.001 |
| GenHlth | 2.38 (1.02) | 3.29 (1.01) | 0.89 | <0.001 |
| Age (category) | 7.79 (3.09) | 9.38 (2.33) | 0.58 | <0.001 |
| PhysHlth (days) | 3.67 (8.10) | 7.95 (11.30) | 0.44 | <0.001 |
| Income (category) | 6.19 (2.02) | 5.21 (2.22) | −0.46 | <0.001 |
| Education (category) | 5.10 (0.97) | 4.75 (1.06) | −0.35 | <0.001 |
| MentHlth (days) | 3.04 (7.21) | 4.46 (8.95) | 0.17 | <0.001 |

### 3.2 Unadjusted associations for binary factors

Hypertension showed a strong crude association (diabetes prevalence 66.8% among those with high blood pressure vs 28.3% without; OR 5.09, 95% CI 4.93–5.26). Difficulty walking (OR 3.81), history of heart disease or attack (OR 3.66), high cholesterol (OR 3.30), and stroke (OR 3.09) were also strongly associated. Physical activity (OR 0.49) and vegetable intake (OR 0.68) were protective in unadjusted analyses. Cholesterol screening (`CholCheck`) yielded a large OR driven by a small unscreened subgroup and should be interpreted as surveillance-related rather than a causal risk factor (Figure 2).

Pearson correlations with diabetes were led by `GenHlth` (*r* = 0.41), `HighBP` (0.38), `BMI` (0.29), `HighChol` (0.29), and `Age` (0.28) (Figure 1). Diabetes prevalence rose monotonically with poorer self-rated health and with older age categories (Figures 6–7). BMI densities were right-shifted among respondents with diabetes (Figure 3).

### 3.3 Multivariable logistic coefficients

After standardization, logistic regression attributed the largest positive odds ratios (per SD) to general health (OR 1.94), BMI (1.72), age (1.54), high blood pressure (1.44), and high cholesterol (1.34). Higher income and heavy alcohol consumption had adjusted ORs below 1. Several lifestyle indicators that were significant univariately attenuated after adjustment, consistent with shared variance with BMI, age, and comorbidity.

### 3.4 Classifier performance

Cross-validated training AUCs were tightly clustered: gradient boosting 0.831 ± 0.002, random forest 0.828 ± 0.002, logistic regression 0.825 ± 0.002. On the held-out test set (n = 14,138), gradient boosting achieved AUC **0.830**, accuracy **0.753**, precision **0.733**, recall **0.795**, F1 **0.763**, and Brier score **0.167** (Table 3; Figure 4). At threshold 0.5, the gradient-boosting confusion matrix was TN 5026, FP 2044, FN 1449, TP 5620.

**Table 3. Test-set performance (20% holdout, threshold 0.5)**

| Model | CV AUC (mean ± SD) | Test AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.825 ± 0.002 | 0.823 | 0.746 | 0.737 | 0.764 | 0.750 | 0.171 |
| Random Forest | 0.828 ± 0.002 | 0.828 | 0.749 | 0.728 | 0.797 | 0.761 | 0.168 |
| Gradient Boosting | 0.831 ± 0.002 | 0.830 | 0.753 | 0.733 | 0.795 | 0.763 | 0.167 |

Random-forest impurity importance ranked `GenHlth`, `HighBP`, `BMI`, `Age`, and `HighChol` highest (Figure 5), aligning with gradient-boosting importance and with the epidemiologic literature. The calibration curve for gradient boosting tracked the diagonal reasonably across probability bins (Figure 8).

---

## 4. Discussion

### 4.1 Principal findings

In a large balanced BRFSS-derived cohort, diabetes status was strongly associated with cardiometabolic burden, adiposity, age, and self-rated health. Ensemble classifiers modestly outperformed logistic regression on AUC while remaining in the same performance band (~0.82–0.83), suggesting that much of the predictive signal is captured by additive linear effects of a few dominant indicators.

### 4.2 Interpretation

Self-rated general health emerged as the single most important tree-model feature. While clinically useful as a summary of perceived wellness, it may partly reflect knowledge of an existing diabetes diagnosis (information bias / reverse association). Hypertension, BMI, and age are more actionable or structural risk markers and retained high importance across methods. Protective crude associations for physical activity and diet are biologically plausible but attenuated after multivariable adjustment.

### 4.3 Limitations

1. **Cross-sectional design** precludes causal inference and temporal ordering.  
2. **Self-report** introduces misclassification of diabetes and behaviors.  
3. **Artificial 50/50 balance** inflates apparent positive predictive value relative to community prevalence; thresholds would need recalibration for screening.  
4. **Curated binary coding** may blend diabetes and prediabetes definitions depending on upstream preprocessing of BRFSS.  
5. **Unmeasured factors** (HbA1c, medications, family history, race/ethnicity detail) are absent.  
6. **Cholesterol-check OR** is susceptible to selection/surveillance bias.

### 4.4 Implications

For teaching scientific writing and applied data science, this analysis demonstrates an end-to-end IMRAD pipeline: data description, association testing, predictive modeling, figure generation, and transparent limitation statements. For public-health practice, the results reinforce prioritizing blood pressure, weight, and age-structured outreach when using survey-like features for risk education—not for standalone diagnosis.

---

## 5. Conclusions

BRFSS health indicators discriminate binary diabetes status with good performance (best test AUC 0.830) in a balanced 2015 cohort. General health, hypertension, BMI, age, and cholesterol status dominate both epidemiologic associations and model importance. Reproducible code and figures accompany this manuscript to support peer review, classroom use, and iterative scientific writing.

---

## Acknowledgments

CDC BRFSS respondents and public data stewards; open-source scientific Python community.

## Data and code availability

- Data: `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` (repository root).  
- Analysis: `scientific_writing/run_analysis.py`.  
- Results: `scientific_writing/analysis_results.json`.  
- Figures: `scientific_writing/figures/fig1`–`fig8`.

## Competing interests

None declared.

## References

1. Centers for Disease Control and Prevention. Behavioral Risk Factor Surveillance System (BRFSS). https://www.cdc.gov/brfss/  
2. American Diabetes Association. Standards of Care in Diabetes. *Diabetes Care* (latest edition).  
3. Tebé C, et al. Assessing discrimination and calibration of predictive models. *Rev Esp Cardiol*.  
4. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *JMLR*. 2011;12:2825–2830.  
5. World Health Organization. Global report on diabetes. Geneva: WHO.

---

## Figure legends

- **Figure 1.** Correlation heatmap of diabetes status and the twelve strongest absolute correlates.  
- **Figure 2.** Unadjusted odds ratios (log scale) with 95% CIs for binary predictors.  
- **Figure 3.** Kernel density of BMI by diabetes status.  
- **Figure 4.** ROC curves for logistic regression, random forest, and gradient boosting on the test set.  
- **Figure 5.** Top 12 random-forest feature importances.  
- **Figure 6.** Diabetes prevalence by self-rated general health category.  
- **Figure 7.** Diabetes prevalence across BRFSS age categories.  
- **Figure 8.** Calibration (reliability) curve for the best-performing model.
