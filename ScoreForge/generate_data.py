"""
Generate synthetic student exam data with 6 core subjects.
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
n = 1000

data = {
    'gender': np.random.choice(['male', 'female'], n),
    'race_ethnicity': np.random.choice(['group A', 'group B', 'group C', 'group D', 'group E'], n),
    'parental_level_of_education': np.random.choice(
        ['some high school', 'high school', 'some college',
         'associate degree', 'bachelor degree', 'master degree'], n),
    'lunch': np.random.choice(['standard', 'free/reduced'], n, p=[0.6, 0.4]),
    'test_preparation_course': np.random.choice(['none', 'completed'], n, p=[0.6, 0.4]),
    'study_hours': np.clip(np.random.normal(5, 2, n), 1, 12).round(1),
}

prep = (np.array(data['test_preparation_course']) == 'completed').astype(int)
edu_map = {
    'some high school': 0, 'high school': 1, 'some college': 2,
    'associate degree': 3, 'bachelor degree': 4, 'master degree': 5
}
edu_score = np.array([edu_map[e] for e in data['parental_level_of_education']])
lunch_bonus = (np.array(data['lunch']) == 'standard').astype(int) * 5

base = 45 + data['study_hours'] * 4.5 + edu_score * 1.5 + lunch_bonus

data['math_score']      = np.clip(base + np.random.normal(0, 10, n) + prep * 10, 0, 100).astype(int)
data['chemistry_score'] = np.clip(base + np.random.normal(0, 12, n) + prep * 8,  0, 100).astype(int)
data['physics_score']   = np.clip(base + np.random.normal(0, 12, n) + prep * 9,  0, 100).astype(int)
data['english_score']   = np.clip(base + np.random.normal(0, 10, n) + prep * 7,  0, 100).astype(int)
data['linux_score']     = np.clip(base - 10 + np.random.normal(0, 15, n) + prep * 12, 0, 100).astype(int)
data['python_score']    = np.clip(base - 5  + np.random.normal(0, 14, n) + prep * 10, 0, 100).astype(int)

df = pd.DataFrame(data)
os.makedirs('notebook/data', exist_ok=True)
df.to_csv('notebook/data/student_exam.csv', index=False)
print(f'Dataset saved: {len(df)} rows')
print(df.describe().round(1))
