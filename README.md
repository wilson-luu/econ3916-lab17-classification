# Classification: When 90% Accurate Is Worthless

## Objective
I fitted a logistic regression to simulated consumer loan applications to show why accuracy breaks down under class imbalance and how choosing a decision threshold from error costs outperforms the default 0.5 cutoff.

## Methodology
* Worked with 6,000 simulated loan applications with a 9.6% default rate, where a rule that approves everyone is 90.4% accurate.
* Fitted a logistic regression in a standardized pipeline and compared its test-set accuracy and confusion matrix at the default 0.5 threshold against the approve-everyone baseline.
* Fitted an unpenalized statsmodels Logit to interpret coefficients as log-odds and odds ratios, and showed how the 1.63 odds ratio for one more prior default produces different probability changes at different starting probabilities.
* Traced declined counts, precision, recall, and accuracy across six decision thresholds.
* Chose a cost-minimizing threshold on cross-validated training probabilities using asymmetric error costs, then priced it once on the test set against the 0.5 default.
* Wrote a reusable `precision_recall_at()` function to compute precision and recall for any model, dataset, and threshold, and evaluated it at the closed-form threshold.

## Key Findings
* At the default 0.5 threshold, logistic regression achieved 90.4% accuracy—identical to approving everyone—while predicting 0 defaults.
* The same 1.63 odds ratio for an additional prior default raised default probability differently depending on the baseline, because logistic regression is linear in log-odds rather than probability.
* Minimizing expected cost on the training folds selected a threshold of 0.121, very close to the closed-form threshold of 0.118.
* On the test set, the 0.121 threshold cut expected cost to $944 per applicant compared with $1,147 at the 0.5 default.
* At the 0.118 closed-form threshold, `precision_recall_at()` returned a precision of 0.181 and a recall of 0.477.
