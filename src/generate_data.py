"""Generate a realistic synthetic loan-applicant dataset (swap in a real one, e.g. Kaggle 'Lending Club' / 'German Credit')."""
import numpy as np, pandas as pd
rng = np.random.default_rng(2026)
n = 5000
age = rng.integers(21, 66, n)
income = np.round(rng.lognormal(10.9, 0.45, n), -2)                 # annual income
emp_years = np.clip(((age - 21) * rng.uniform(0.2, 0.9, n)).round(1), 0, 40)
credit_score = np.clip(rng.normal(680, 70, n) + (income - 55000) / 4000, 450, 850).round(0)
loan_amt = np.round(income * rng.uniform(0.1, 0.9, n), -2)
term = rng.choice([36, 60], n, p=[.65, .35])
home = rng.choice(["Rent", "Mortgage", "Own"], n, p=[.45, .40, .15])
purpose = rng.choice(["Debt Consolidation", "Home Improvement", "Car", "Education", "Medical", "Business"], n,
                     p=[.35, .15, .15, .12, .10, .13])
dti = np.clip(rng.normal(18, 8, n) + loan_amt / income * 10, 2, 60).round(1)   # debt-to-income %
delinq = rng.poisson(np.clip((700 - credit_score) / 150, 0.05, 2), n)
util = np.clip(rng.normal(45, 22, n), 0, 100).round(1)                 # credit utilisation %
int_rate = np.clip(22 - (credit_score - 450) / 28 + (term == 60) * 1.5 + rng.normal(0, 1, n), 5, 30).round(2)

logit = (-2.6 - 0.011 * (credit_score - 680) + 0.045 * (dti - 18) + 0.35 * delinq + 0.012 * (util - 45)
         + 0.9 * (loan_amt / income) - 0.000006 * (income - 55000) - 0.03 * emp_years
         + 0.35 * (term == 60) + 0.25 * (purpose == "Business") + 0.2 * (home == "Rent"))
default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame(dict(age=age, annual_income=income, employment_years=emp_years, credit_score=credit_score,
                       loan_amount=loan_amt, term_months=term, interest_rate=int_rate, dti=dti,
                       credit_utilization=util, past_delinquencies=delinq, home_ownership=home,
                       loan_purpose=purpose, default=default))
# realistic mess
for col, f in [("employment_years", .05), ("credit_utilization", .03), ("annual_income", .02)]:
    df.loc[rng.choice(n, int(n * f), replace=False), col] = np.nan
df = pd.concat([df, df.sample(25, random_state=3)], ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "loan_id", range(100001, 100001 + len(df)))
df.to_csv("data/loan_data.csv", index=False)
print(df.shape, "default rate:", round(df.default.mean(), 3))
