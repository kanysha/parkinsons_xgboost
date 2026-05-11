from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_URL = "https://storage.yandexcloud.net/academy.ai/practica/parkinsons.data"
OUTPUT_DIR = Path("outputs")
RANDOM_STATE = 42


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL)
    print("Размер набора данных:", df.shape)
    print("Столбцы:", list(df.columns))
    return df


def prepare_dataset(df: pd.DataFrame):
    if "status" not in df.columns:
        raise ValueError("Dataset must contain `status` target column.")

    x = df.drop(columns=["status"])
    if "name" in x.columns:
        x = x.drop(columns=["name"])

    y = df["status"]
    return x, y


def save_target_distribution_plot(y: pd.Series) -> None:
    plt.figure(figsize=(7, 5))
    sns.countplot(x=y)
    plt.title("Распределение целевой переменной: статус Паркинсона")
    plt.xlabel("Статус: 0 = здоровый, 1 = Паркинсон")
    plt.ylabel("Количество образцов")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=200)
    plt.close()


def save_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(14, 11))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0)
    plt.title("Тепловая карта корреляции признаков")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()


def save_confusion_matrix_plot(y_true, y_pred) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Матрица ошибок (Confusion Matrix)")
    plt.xlabel("Предсказанная метка")
    plt.ylabel("Истинная метка")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close()


def save_roc_curve_plot(y_true, y_proba, auc_score: float) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC-кривая")
    plt.xlabel("Доля ложноположительных срабатываний (FPR)")
    plt.ylabel("Доля истинноположительных срабатываний (TPR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
    plt.close()


def save_feature_importance_plot(model: XGBClassifier, feature_names, top_n: int = 15) -> None:
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(9, 7))
    sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
    plt.title(f"Топ-{top_n} важнейших признаков")
    plt.xlabel("Важность")
    plt.ylabel("Признак")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=200)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_dataset()
    x, y = prepare_dataset(df)

    save_target_distribution_plot(y)
    save_correlation_heatmap(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
    )

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
    }

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
        verbose=0,
    )

    grid.fit(x_train_scaled, y_train)
    best_model = grid.best_estimator_

    y_pred = best_model.predict(x_test_scaled)
    y_proba = best_model.predict_proba(x_test_scaled)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)

    print("\nЛучшие параметры:")
    print(grid.best_params_)
    print(f"\nТочность на тесте: {accuracy:.4f}")
    print(f"ROC-AUC: {auc_score:.4f}")
    # Формируем отчет по классификации в виде словаря и форматируем его по-русски
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    def format_classification_report_ru(rdict: dict) -> str:
        lines = []
        header = f"{'Класс':<15}{'точность':>10}{'полнота':>10}{'f1-мера':>10}{'поддержка':>12}"
        lines.append(header)
        lines.append('-' * len(header))

        # порядок: числовые метки по возрастанию, затем avg и accuracy
        keys = [k for k in rdict.keys() if k not in ('accuracy', 'macro avg', 'weighted avg')]
        # sort numeric labels if possible
        try:
            keys_sorted = sorted(keys, key=lambda x: float(x))
        except Exception:
            keys_sorted = keys

        for k in keys_sorted:
            v = rdict[k]
            if isinstance(v, dict):
                precision = v.get('precision', 0.0)
                recall = v.get('recall', 0.0)
                f1 = v.get('f1-score', v.get('f1_score', 0.0))
                support = int(v.get('support', 0))
                lines.append(f"{str(k):<15}{precision:10.2f}{recall:10.2f}{f1:10.2f}{support:12d}")

        # Добавляем accuracy, macro avg и weighted avg если есть
        if 'accuracy' in rdict:
            acc = rdict['accuracy']
            lines.append('\n' + f"{'accuracy':<15}{acc:>10.2f}")

        for avg in ('macro avg', 'weighted avg'):
            if avg in rdict:
                v = rdict[avg]
                precision = v.get('precision', 0.0)
                recall = v.get('recall', 0.0)
                f1 = v.get('f1-score', v.get('f1_score', 0.0))
                support = int(v.get('support', 0))
                # Русские названия для avg
                name = 'macro avg' if avg == 'macro avg' else 'weighted avg'
                lines.append(f"{name:<15}{precision:10.2f}{recall:10.2f}{f1:10.2f}{support:12d}")

        return '\n'.join(lines)

    report_text_ru = format_classification_report_ru(report_dict)
    print('\nОтчет по классификации:')
    print(report_text_ru)

    save_confusion_matrix_plot(y_test, y_pred)
    save_roc_curve_plot(y_test, y_proba, auc_score)
    save_feature_importance_plot(best_model, x.columns)

    with (OUTPUT_DIR / "metrics.txt").open("w", encoding="utf-8") as file:
        file.write("Отчет по обнаружению болезни Паркинсона\n")
        file.write("====================================\n\n")
        file.write(f"Лучшие параметры: {grid.best_params_}\n")
        file.write(f"Точность: {accuracy:.4f}\n")
        file.write(f"ROC-AUC: {auc_score:.4f}\n\n")
    # Записываем русскоязычный отчет по классификации
    file.write(report_text_ru)

    print(f"\nОтчеты и графики сохранены в: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
