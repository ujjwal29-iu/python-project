import os
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = os.path.join('notebook', 'data', 'student_exam.csv')
TRAIN_PATH = os.path.join('artifacts', 'train.csv')
TEST_PATH  = os.path.join('artifacts', 'test.csv')


def ingest_data():
    df = pd.read_csv(DATA_PATH)
    os.makedirs('artifacts', exist_ok=True)
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f'Train: {len(train)}, Test: {len(test)}')
    return TRAIN_PATH, TEST_PATH


if __name__ == '__main__':
    ingest_data()
