# IntelliRetain AI | Data dictionary and experiment rules

All files are synthetic CSVs. Money is in PKR. Months 1–24 are consecutive periods. All events in month t are available at its close. No true hidden-state labels are provided.

| File | Rows | Grain and fields |
|---|---:|---|
| customers | 5,000 | customer_id (key), region, tenure_start (months before month 1), member (initial membership 1=yes, 0=no) |
| products | 500 | product_id (key), category, price and unit_cost per item, constant across months |
| behavior | 120,000 | unique customer_id and month, visits (count), minutes (monthly total, blank means unknown), signal (L below 3 visits, M 3–7, H 8+) |
| transactions | 75,000 | event_id, customer_id, month, product_id, quantity. One row counts as one purchase. Revenue = price × quantity. Gross contribution = (price − unit_cost) × quantity. |
| interventions | 40,000 | event_id, customer_id, month, action. Historical contacts can repeat. |
| complaints | 8,000 | event_id, customer_id, month, issue (delivery, billing or quality) |

Event IDs are unique within each file. Join customers and products by their keys. A missing event group means zero recorded events. Missing minutes do not imply zero. Inspect unusually large durations. ID fields are for joins and auditing only. Historical actions are observational and do not determine simulated action effects.

## Fixed HMM
Use state order engaged, neutral, at risk. Initial probabilities [0.55, 0.30, 0.15]. Rows are current states. Transition columns are next states in the same order. Emission columns are L, M, H.
- Transition rows [0.78,0.18,0.04], [0.18,0.62,0.20], [0.06,0.19,0.75].
- Emission rows [0.08,0.25,0.67], [0.30,0.48,0.22], [0.74,0.21,0.05].
Use the initial distribution before the first emission. These are modeling assumptions. Do not interpret decoded states as known facts.

## Time folds
All ranges inclusive. Each training window starts at 6. Each pair below is (last training snapshot, validation snapshot). The two intervening months are excluded as snapshots so training labels mature before validation.
- Outer (12,15) with inner (6,9), (9,12).
- Outer (15,18) with inner (6,9), (9,12), (12,15).
- Rank candidates by mean inner average precision. Select the model family using outer average precision. Retune on development using all four inner-style pairs through (15,18). Choose the decision threshold on pooled forward validation probabilities. For SVM use chronological calibration or a past-only calibration block. Refit using eligible development data and freeze before testing.
- For slow models use a reproducible stratified sample of up to 3,000 training rows per fold for comparisons. Keep validation and test sets complete. Report any sampling. Use small seeded samples for explanations.

## Environment supplied in starter.py
Call simulate(risk, action, rng, cost_factor=1) with a NumPy default_rng and integer indices. Risk 0/1/2 corresponds to probability below .30, .30 to below .60, or .60 and above. Only the initial risk comes from the prediction. Thereafter follow the simulator.
- Action indices 0–5 are wait, email, sms, voucher, loyalty, call. Costs [0,10,25,500,750,1000]. Multiply costs by cost_factor for a cost shock. Baseline adverse-event probabilities by risk are [.10,.35,.70].
- Relative reduction = action effect [0,.04,.07,.27,.34,.42] × risk responsiveness [.10,.65,1]. The expected one-step incremental contribution is 4,500 × adverse-event probability × relative reduction.
- A uniform draw below the adjusted probability sets next risk to high. Otherwise risk improves by one level, bounded at low. Avoiding an event that would have occurred under waiting earns 4,500. The returned reward already subtracts the action cost. Do not subtract it twice.
- Net benefit = sum of undiscounted rewards. Incremental contribution = net benefit + spend. ROI = 100 × net benefit / spend, undefined at zero spend. Q values use discounting and are not cash receipts. Use one random draw per customer per month in fixed ID order, including waiting, with the same evaluation seeds across policies.
