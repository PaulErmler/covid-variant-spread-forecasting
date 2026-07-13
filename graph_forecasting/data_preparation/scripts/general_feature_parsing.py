# %% 
import pandas as pd
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config import COUNTY_GENERAL_FEATURES_PATH, AMR_GENERAL_FEATURES_PATH, ROR_GENERAL_FEATURES_PATH, STATE_GENERAL_FEATURES_PATH

general_features = pd.read_csv(COUNTY_GENERAL_FEATURES_PATH)

print(general_features.head())

# %%
pd.DataFrame(general_features.columns).to_csv("general_features_columns.csv", index=False)
# %%
import matplotlib.pyplot as plt

variant_features_path = Path("graph_forecasting/data/artifacts/variant_features/county_features.csv")
df = pd.read_csv(variant_features_path)
if 'prevalence' in df.columns:
    print("Max prevalence:", df['prevalence'].max())
    percentile_99 = df['prevalence'].quantile(0.99)
    print("99th percentile of prevalence:", percentile_99)

    # Cap all prevalence values at the 99th percentile
    prevalence_capped = df['prevalence'].clip(upper=percentile_99)

    plt.figure(figsize=(8, 5))
    plt.hist(prevalence_capped.dropna(), bins=500, edgecolor='black')
    plt.title('Histogram of Prevalence (capped at 99th percentile)')
    plt.xlabel('Prevalence')
    plt.ylabel('Frequency')
    plt.show()
else:
    print("Column 'prevalence' not found in", variant_features_path)


# %%
