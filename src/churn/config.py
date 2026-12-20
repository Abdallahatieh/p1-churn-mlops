from pathlib import Path

SEED = 42
RAW = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
TEST_SIZE = 0.2

# Business assumptions (document them in an ADR):
# a churned customer = roughly a year of lost revenue
COST_FN = 12 * 20.0  # missed a customer who churns: 12 months x KWD 20 average bill
COST_FP = 10.0  # gave a retention discount to someone who would have stayed
