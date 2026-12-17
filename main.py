import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Simulate claims data
np.random.seed(42)
df = pd.DataFrame({
    'provider_id': np.random.choice(range(1000), 5000),
    'num_procedures': np.random.poisson(3, 5000),
    'total_charge': np.random.uniform(100, 2000, 5000),
    'patient_age': np.random.randint(18, 90, 5000)
})

# Inject fraud (2% of providers, 10% claims)
fraud_providers = np.random.choice(df['provider_id'].unique(), 20)
df['is_fraud'] = ((df['provider_id'].isin(fraud_providers)) & (df['num_procedures'] > 8)).astype(int)

# Anomaly detection
X = df[['num_procedures', 'total_charge', 'patient_age']]
iso_forest = IsolationForest(contamination=0.05, random_state=42)
df['anomaly'] = iso_forest.fit_predict(X)

# Financial recovery estimate
fraud_mask = (df['anomaly'] == -1)
avg_claim = df[fraud_mask]['total_charge'].mean()
potential_savings = fraud_mask.sum() * avg_claim * 0.5  # assume 50% recovery
print(f"Estimated annual savings: ${potential_savings:,.0f}")
