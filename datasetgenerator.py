import numpy as np
import pandas as pd

# Parameters
num_samples = 100000
np.random.seed(42)

# 1. Location & Probabilities
locations = ['Urban', 'Suburban', 'Rural']
data_locations = np.random.choice(locations, num_samples, p=[0.4, 0.4, 0.2])

# 2. Bedrooms & Area Logic (Standard Indian BHK Sizes)
bedrooms = np.random.choice([1, 2, 3, 4, 5], num_samples, p=[0.15, 0.35, 0.3, 0.15, 0.05])
area = []
for b in bedrooms:
    if b == 1: area.append(np.random.randint(450, 750))
    elif b == 2: area.append(np.random.randint(800, 1250))
    elif b == 3: area.append(np.random.randint(1300, 2100))
    elif b == 4: area.append(np.random.randint(2200, 3600))
    else: area.append(np.random.randint(3700, 5500))

# 3. Scores correlated with Location
scores_cols = ['education_score', 'healthcare_score', 'shopping_score', 'transport_score', 
               'employment_score', 'govt_security_score', 'infrastructure_score']
scores_data = {col: [] for col in scores_cols}
for loc in data_locations:
    for col in scores_cols:
        if loc == 'Urban': scores_data[col].append(np.random.randint(6, 10))
        elif loc == 'Suburban': scores_data[col].append(np.random.randint(4, 9))
        else: scores_data[col].append(np.random.randint(2, 7))

# 4. Create DataFrame & Calculate Price
df = pd.DataFrame({'area': area, 'bedrooms': bedrooms, 'location': data_locations, **scores_data})
df['bathrooms'] = df['bedrooms'] + np.random.choice([0, 1], num_samples, p=[0.7, 0.3])
df['age'] = np.random.randint(0, 41, num_samples)

def get_price(row):
    # Base rates per sqft in India
    rates = {'Urban': np.random.randint(12000, 28000), 
             'Suburban': np.random.randint(5000, 11000), 
             'Rural': np.random.randint(1500, 4500)}
    price = row['area'] * rates[row['location']]
    
    # Adjust for Age & Amenities
    age_mult = 1.10 if row['age'] < 5 else (0.85 if row['age'] > 20 else 1.0)
    score_sum = sum(row[c] for c in scores_cols)
    score_mult = 1 + (score_sum - 35) / 100
    
    return int(price * age_mult * score_mult * np.random.uniform(0.95, 1.05))

df['price'] = df.apply(get_price, axis=1)

# Ensure column order matches specification
column_order = [
    'area','bedrooms','bathrooms','age','education_score','healthcare_score',
    'shopping_score','transport_score','employment_score','govt_security_score',
    'infrastructure_score','price','location'
]
# reorder DataFrame before saving
df = df[column_order]
df.to_csv('newdataset.csv', index=False)