# ML_lab4 — Классификация изображений CIFAR-100: классические методы, ансамбли, свёрточные сети

Лабораторная работа №4 по дисциплине «Машинное обучение» (ДГТУ), вариант 18.
Автор: Фролов Е.С., группа ИПБП41.

Задачи варианта 18: бинарная (суперкласс trees против остальных), многоклассовая (maple, palm, pine) с
категориальными метками и с one-hot кодированием, многометочная (rocket, pickup truck, oranges: класс + суперкласс).
Методы: KNN, SVM, решающее дерево, случайный лес, бэггинг, градиентный бустинг (XGBoost) с подбором
гиперпараметров и три свёрточные сети на PyTorch (один свёрточный слой; несколько слоёв; свёртки + pooling + BatchNorm).
Результаты: Accuracy на тесте, матрицы ошибок, кривые обучения, число параметров сетей.

## Запуск

    pip install -r requirements.txt
    # скачать cifar-100-python.tar.gz (https://www.cs.toronto.edu/~kriz/cifar.html) в папку со скриптом
    python lab4.py

Скрипт сам распаковывает архив в `data/`. Номер варианта задаётся константами в начале `lab4.py`
(`BIN_SUPER`, `MULTI`, `MLAB`). Полный расчёт занимает около 20 минут на 2 ядрах CPU; `QUICK=1 python lab4.py` —
быстрая проверка на малой выборке.

## Содержимое

- `lab4.py` — весь расчёт;
- `results_Comparison.xlsx` — итоговые таблицы;
- `results/` — графики (`fig_cm_T*.png` — матрицы ошибок, `fig_curves_T*.png` — кривые обучения,
  `fig_accuracy.png`, `fig_t1_balanced.png`, `fig_samples.png`), `results_table.csv`, `best_hyperparams.json`,
  `cnn_history.csv`, `cnn_params.csv`, `predictions.npz`, журнал `log.txt`.
