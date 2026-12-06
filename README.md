# Курсовая работа: классификация грибов + генератор анекдотов

Тема: «Разработка системы классификации съедобности грибов методом трансферного обучения совместно с моделью глубокого обучения для генерации анекдотов».

Студент: Махинов Александр, группа 3-ИАИТ-109.
Дисциплина: «Машинное и глубокое обучение», Самарский государственный технический университет.

## Структура

- `dataset/mushrooms_edible_poisonous.zip` — обработанный датасет изображений грибов (2 класса: `edible`, `poisonous`), 224×224, JPEG. Архив меньше 25 МБ.
- `code/prep_mushroom.py` — подготовка датасета из исходных parquet-файлов: обрезка по bbox, удаление почти дубликатов, приведение к 224×224.
- `code/train_transfer.py` — обучение MobileNetV2, EfficientNetB0 и VGG16 методом трансферного обучения (TensorFlow/Keras).
- `code/prep_jokes_safe.py` — фильтрация корпуса анекдотов.
- `code/train_jokes.py` — обучение генератора анекдотов с нуля (word-level LSTM/GRU, PyTorch).
- `assets/dataset_samples.png` — примеры изображений датасета.

## Датасет

Исходный набор: открытый датасет Roboflow Universe «Грибы» (12 популярных видов грибов, разметка edible/poisonous):
https://universe.roboflow.com/-f5ncc/-b1w3z

Зеркало на Hugging Face:
https://huggingface.co/datasets/SoFa325/12_popular_russia_mushrooms_edible_poisonous

После обработки: 1841 изображение (762 съедобных, 1079 ядовитых). Исходные изображения обрезаны по рамке объекта, приведены к квадрату и размеру 224×224; почти дубликаты удалены по перцептивному хешу.

## Запуск

```bash
pip install tensorflow matplotlib pandas scikit-learn pillow
python code/train_transfer.py
```

Для генератора:

```bash
pip install torch matplotlib numpy
python code/train_jokes.py
```
