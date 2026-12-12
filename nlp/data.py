import html
from pathlib import Path
import pandas as pd

DATASET = Path(__file__).resolve().parent / 'dataset' / 'spam.csv'


def load_data(path=DATASET):
    """Preserve the original classifier cleaning and duplicate removal."""
    raw = pd.read_csv(path, encoding='latin-1')
    if not {'v1', 'v2'}.issubset(raw.columns) or not raw.v2.notna().all():
        raise ValueError('Invalid dataset columns or missing messages')
    messages = raw.iloc[:, 1:].fillna('').astype(str).agg(','.join, axis=1).str.rstrip(',')
    data = pd.DataFrame({'label': raw.v1, 'message': messages.map(html.unescape)})
    if set(data.label) != {'ham', 'spam'}:
        raise ValueError('Expected ham and spam labels')
    return data.drop_duplicates().reset_index(drop=True)


def split_data(data, seed=42):
    train = data.groupby('label').sample(frac=.8, random_state=seed)
    test = data.drop(train.index)
    sub_train = train.groupby('label').sample(frac=.8, random_state=seed)
    validation = train.drop(sub_train.index)
    return sub_train, validation, train, test


if __name__ == '__main__':
    data = load_data()
    print(data.head())
    print(data.label.value_counts())
