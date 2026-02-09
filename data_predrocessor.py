from typing import Literal

import pandas as pd
from pandas.api.types import is_numeric_dtype

class DataPreprocessor:
    def __init__(self, dataset: pd.DataFrame) -> None:
        if not isinstance(dataset, pd.DataFrame):
            raise TypeError("Датасет должен быть pandas DataFrame")

        self.dataset = dataset.copy()

        self.dropped_columns = []
        self.categorical_columns = []
        self.ohe_columns = []
        self.numeric_columns = []

    def remove_missing(
            self,
            threshold: float = 0.5
    ) -> None:

        if not 0 <= threshold <= 1:
            raise ValueError("Граница должна находиться в диапазоне от 0 до 1")

        for column_name in self.dataset.columns:
            ratio = self.dataset[column_name].isna().mean()

            if ratio > threshold:
                self.dropped_columns.append(column_name)
                self.dataset.drop(columns=[column_name], inplace=True)
                continue

            if is_numeric_dtype(self.dataset[column_name]):
                self.dataset[column_name] = self.dataset[column_name].fillna(self.dataset[column_name].median())
            else:
                self.dataset[column_name] = self.dataset[column_name].fillna(self.dataset[column_name].mode()[0])

    def encode_categorical(
            self,
            column_names: list[str] | None = None
    ) -> None:

        if column_names is None:
            column_names = self.dataset.select_dtypes(include=['str']).columns

        missing = set(column_names) - set(self.dataset.columns)
        if missing:
            raise ValueError(f"Колонки не найдены: {missing}")

        self.categorical_columns = column_names

        encoded = pd.get_dummies(self.dataset, columns=column_names, drop_first=False)

        self.ohe_columns = list(set(encoded.columns) - set(self.dataset.columns))

        self.dataset = encoded

    def normalize_numeric(
            self,
            method: Literal['minmax', 'std'] = 'minmax',
            column_names: list[str] | None = None
    ) -> None:

        if method not in ("minmax", "std"):
            raise ValueError("Метод должен быть 'minmax' или 'std'")

        if column_names is None:
            column_names = self.dataset.select_dtypes(include=['int64', 'float64']).columns

        missing = set(column_names) - set(self.dataset.columns)
        if missing:
            raise ValueError(f"Колонки не найдены: {missing}")


        self.numeric_columns = column_names

        if method == 'minmax':
            self.dataset[column_names] = (self.dataset[column_names] - self.dataset[column_names].min()) / (
                    self.dataset[column_names].max() - self.dataset[column_names].min())
        else:
            self.dataset[column_names] = (self.dataset[column_names] - self.dataset[column_names].mean()) / \
                                         self.dataset[
                                             column_names].std()

    def fit_transform(
            self,
            threshold: float = 0.5,
            method: Literal['minmax', 'std'] = 'minmax',
            numeric_columns: list[str] | None = None,
            encoded_columns: list[str] | None = None
    ) -> pd.DataFrame:

        self.remove_missing(threshold=threshold)
        self.encode_categorical(column_names=encoded_columns)
        self.normalize_numeric(column_names=numeric_columns, method=method)

        return self.dataset


def main():
    df = pd.read_csv('titanic.csv')
    prec = DataPreprocessor(df)

    updated = prec.fit_transform()
    print(updated.head())
if __name__ == "__main__":
    main()
