# Тестовое задание в Avito Data Science Bootcamp

Тестовое задание по извлечению максимальной цены,
предложенной покупателем в диалоге.

Итоговое решение представляет собой взвешенный ансамбль
Logistic Regression, CatBoost и RuBERT-tiny2 с резервным
извлечением цен.

## Запуск

Установить зависимости:

```bash
uv sync --locked
```

Поместить исходные `train.csv`, `val.csv` и `test.csv`
в директорию `data/`.

Для загрузки весов RuBERT необходим Git LFS:

```bash
git lfs install
git lfs pull
```

Генерация предсказаний:

```bash
uv run python inference.py data/test.csv answer.csv
```

Проверка на validation:

```bash
uv run python inference.py data/val.csv validation_predictions.csv
```

## Эксперименты

- `01_eda.ipynb` - анализ данных и baseline.
- `02_ml.ipynb` - логистическая регрессия.
- `03_catboost.ipynb` - CatBoost.
- `04_transformer.ipynb` - RuBERT, ансамбли и анализ ошибок.

## Результаты

| Модель | Validation Macro-F1 |
|---|---:|
| Regex baseline | 0.556534 |
| Logistic Regression | 0.772961 |
| CatBoost | 0.773301 |
| RuBERT-tiny2 | 0.765626 |
| Weighted ensemble | 0.781938 |
| Final model + fallback | 0.782501 |

Macro-F1 на Stepik: **0.80103**.

| Категория | Test F1 |
|---|---:|
| Goods | 0.911 |
| Realty | 0.838 |
| Services | 0.556 |
| Transport | 0.899 |