from extract import extract_data
from transform import transform_data
from load import load_data

# Extract Data
df = extract_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Transform Data
df = transform_data(df)

# Load Data
load_data(df, "processed/telco_customer_churn_clean.parquet")
