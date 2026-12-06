# Курсовая работа: классификация грибов + генератор анекдотов

Тема: «Разработка системы классификации съедобности грибов методом трансферного обучения совместно с моделью глубокого обучения для генерации анекдотов».

Студент: Махинов Александр, группа 3-ИАИТ-109.
Дисциплина: «Машинное и глубокое обучение», Самарский государственный технический университет.

## Результаты

| Компонент | Результат |
|---|---|
| VGG16 (вариант 13) | точность на тесте 87,88 %, AUC 0,9346 |
| EfficientNetB0 | 86,36 %, AUC 0,9328 |
| MobileNetV2 | 86,36 %, AUC 0,9255 |
| Лучшая LLM (Ollama) | gemma3:1b, 19 из 20 баллов |
| Дообучение rugpt3small | перплексия 4835,82 → 25,93 |
| LSTM с нуля | тестовая перплексия 64,82 |
| GRU с нуля | тестовая перплексия 64,89 |

## Структура

- `dataset/mushrooms_edible_poisonous.zip` — обработанный датасет (2 класса: `edible`, `poisonous`), 1841 изображение 224×224, архив 17,6 МБ.
- `code/prep_mushroom.py` — подготовка датасета: обрезка по bbox, удаление почти дубликатов, resize.
- `code/train_transfer.py` — обучение MobileNetV2, EfficientNetB0 и VGG16 (TensorFlow/Keras).
- `code/prep_jokes_safe.py` — фильтрация корпуса анекдотов.
- `code/train_jokes.py` — генератор анекдотов с нуля (word-level LSTM/GRU, PyTorch).
- `code/finetune_rugpt.py` — дообучение rugpt3small на анекдотах (HuggingFace Transformers).
- `results/` — сводки JSON и ключевые графики.

## Датасет

Исходный набор: Roboflow Universe «Грибы» (12 видов, разметка edible/poisonous):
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

Для файнтюнинга:

```bash
pip install transformers datasets accelerate torch
python code/finetune_rugpt.py
```

## Ограничения

Система классификации является учебной и не может использоваться как реальный определитель грибов: часть ошибок приходится на пропуск ядовитых экземпляров, а разметка исходного датасета содержит шум.
