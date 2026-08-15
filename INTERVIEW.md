# Interview guide — Telco Churn & CLV

Use this to explain the project in every round. Speak in this order: **problem → data → leakage/split → features → imbalance → models → metrics → SHAP → API/deploy → business action**.

---

## 30-second pitch

I built an end-to-end churn and customer-value system for a telecom company. I trained logistic regression, random forest, and XGBoost on the IBM Telco dataset with a stratified split, handled the 26.5% churn imbalance with SMOTE on the linear model and class weights on the trees, explained the winner with SHAP, and served churn probability plus 12-month revenue at risk from a Dockerized FastAPI `/predict` endpoint.

---

## 2-minute walkthrough (use this in the first round)

**Business problem.** About one in four customers churn. Retention budget is limited, so we should not treat every customer the same. We want: (1) who is likely to leave, (2) how much revenue that leave would cost.

**Data.** 7,043 customers. Features are demographics, services, contract, billing. Target is `Churn`. `TotalCharges` is stored as text and is blank when tenure is 0 — I coerce it to numeric and fill 0. I drop `customerID`.

**Split.** 80/20 stratified on churn. If I used a random split, a lucky test set could have too few churners and AUC would lie. Stratify keeps ~26.5% churn in both sides.

**Feature engineering (this is the “I didn’t just dump CSV into XGBoost” part).**

1. **Tenure buckets** — churn is highest in the first year. A 3-month and a 40-month customer are not the same linearly.
2. **Service-count aggregate** — count of Yes on security, backup, protection, tech support, TV, movies. More products = higher switching cost.
3. **Contract interactions** — fiber × month-to-month, senior × month-to-month, electronic check × month-to-month. Interactions matter because the risk is a *combination*, not a single column.

**Imbalance.** Accuracy of a dummy “always No” model is ~73%. Useless. I used SMOTE only on the logistic regression training matrix after encoding, never on test. Trees used `class_weight` / `scale_pos_weight`. Combining SMOTE and class weights on the same model can over-correct, so I did not do that on XGBoost.

**Models.** Logistic regression is the baseline I can explain with coefficients. Random forest catches non-linearities. XGBoost is usually the winner on tabular churn. I pick the best by **test ROC-AUC**, then set the decision threshold with **F2** so recall is preferred (missing a churner is more expensive than a wasted call).

**SHAP.** Global mean |SHAP| ranking tells product/retention which levers matter: contract type, tenure, fiber, payment method, monthly charges. I store that ranking and return the top drivers with each prediction.

**CLV layer.** This is not a full survival/CLV econometric model. It is a ranking layer: `revenue_at_risk = MonthlyCharges × 12 × P(churn)`. A $20 customer at 90% risk and a $120 customer at 40% risk get different priority.

**API.** FastAPI `POST /predict` applies the same `engineer_features` function used in training, then the fitted preprocessor, then the model. Same code path → no train/serve skew on features. Docker + Render/Railway so it is a live URL, not a notebook.

---

## Likely questions and answers

### Why not accuracy?

Because the majority class is “stayed.” A model that never predicts churn is ~73% accurate and catches zero churners. Interviewers want AUC (ranking quality) plus precision/recall at an operating point.

### What is ROC-AUC vs PR-AUC?

ROC-AUC is the chance a random churner scores higher than a random non-churner. PR-AUC focuses on the positive class and is stricter when positives are rare. I report both.

### Why stratified split?

Churn is 26.5%. A non-stratified 20% test draw can randomly shift that rate. Stratify preserves the rate so metrics are comparable.

### Did you leak the target?

No. `Churn` is only `y`. `TotalCharges` is historical billed amount, not future churn. I would not use “days since last ticket after churn date” or post-churn fields if they existed.

### Why SMOTE only on train? Why only for logistic regression?

SMOTE invents synthetic minority rows in feature space. If I SMOTE before splitting, synthetic points derived from test customers leak into train. Trees already handle imbalance with leaf class weights; SMOTE can add noisy points. Linear models benefit more from a balanced cloud of points.

### What is `scale_pos_weight`?

In XGBoost it up-weights the minority gradient: `n_negative / n_positive` on the **training** fold only.

### Why F2 for the threshold, not 0.5?

0.5 assumes equal cost of false positive and false negative. A retention call is cheap; losing a customer is expensive. F2 weights recall more than precision. In production I would tune on a cost matrix from finance, not F2.

### Why buckets instead of raw tenure?

Raw tenure is still in the model. Buckets add a non-linear step: 0–12 is a different regime. Trees could learn this from tenure alone; buckets help logistic regression and make plots/stories clearer.

### Explain fiber × month-to-month.

Fiber customers pay more and expect quality. Month-to-month means they can leave next month. Together they are a high-churn segment in this dataset. The interaction is a 0/1 flag so the linear model can give that combo its own coefficient.

### How does SHAP work (simple)?

SHAP assigns each feature a contribution to moving the prediction away from the average prediction, based on cooperative game theory (Shapley values). TreeSHAP computes this efficiently for trees. Positive SHAP on “month-to-month” means that feature pushed churn probability up for that customer.

### Global vs local SHAP?

I ship **global** mean |SHAP| with the API (stable, small JSON). Local SHAP for one customer is possible with TreeExplainer at request time but is slower; I mention it as a next step.

### Is this real CLV?

Honest answer: it is **revenue-at-risk**, a first-order CLV proxy. True CLV needs discount rate, margin, expected lifetime (survival model), and expansion revenue. Interviewers respect this honesty. Next step: Cox / Weibull survival or BG/NBD if we had event logs.

### How would you put this in production at a company?

Batch score the warehouse nightly; push high-risk, high-CLV IDs to a CRM campaign; monitor PSI/drift on tenure and contract mix; retrain on a schedule; A/B test offers. The API is for real-time (call center) scoring.

### How do you avoid train/serve skew?

One `engineer_features()` function imported by `src.train` and `api.main`. Preprocessor is pickled. Input schema is Pydantic with the same IBM columns.

### What would you do with more time?

Calibration (isotonic), cost-sensitive threshold from actual offer cost, survival model for remaining tenure, fairness check on SeniorCitizen/gender, online monitoring, and a champion/challenger model.

### Why Docker?

Same Python, same pickles, same port mapping on laptop and Render. Free-tier PaaS expects a container or a Procfile.

### Security?

No auth on the free demo. In a real service: API key, no PII in logs, rate limits. Dataset is public/synthetic-style demo data.

---

## Metrics you should memorize after training

Open `models/metadata.json` and remember:

- Best model: **XGBoost** (chosen by PR-AUC; ROC-AUC was tied with RF at ~0.84)
- Test ROC-AUC: **0.8414**
- Test PR-AUC: **0.6560**
- At 0.5: precision 0.52, recall 0.75, F1 0.61
- At F2 threshold 0.225: precision 0.43, recall **0.93** (catch almost all churners, more calls)
- Train/test churn rate: **26.54% / 26.54%** (stratify worked)
- Top SHAP: month-to-month contract, tenure, contract×monthly, no online security, fiber

If asked “what did you get?”, quote those numbers, then immediately say what you would *do* with them (call month-to-month fiber customers in month 1–12).

---

## Whiteboard formula

```
P(churn | x) = model(engineer(x))
risk_band    = high if p ≥ 0.65 else medium if p ≥ 0.35 else low
$ at risk    = MonthlyCharges × 12 × P(churn)
priority     = rank by $ at risk (or by p if campaign capacity is the bottleneck)
```

---

## Trap questions

- **“Did you use the test set to pick features?”** No. Feature list was defined from domain knowledge; model comparison used the held-out test once. A stricter setup would use a validation fold for threshold and only report test at the end.
- **“SMOTE on the whole dataset?”** Never.
- **“Why XGBoost over a neural net?”** 7k rows, mixed categoricals, strong baselines; GBTs win this size. A net would overfit without careful regularization.
- **“Is 0.84 AUC good?”** For this public dataset, published notebooks often land ~0.83–0.87. I care more that recall at the business threshold is usable than that I squeezed 0.01 AUC with leaked features.
