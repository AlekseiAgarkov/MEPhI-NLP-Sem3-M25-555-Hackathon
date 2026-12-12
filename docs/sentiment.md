# Тональность клиента в ходе обращения

## Результаты

По валидационному macro-F1 выбран вариант, который объединяет TF-IDF всей видимой истории с отдельными признаками последней реплики. Отдельная реплика помогает учесть свежий сигнал об успехе или новой проблеме.

| Вариант | Macro-F1 на валидации |
|---|---:|
| Мажоритарный baseline | 0,270 |
| TF-IDF слов | 0,674 |
| TF-IDF слов и символов | 0,694 |
| TF-IDF слов диалога и последней реплики | **0,734** |

| Видимая история | Диалоги в аудите | Support negative / neutral / positive | Macro-F1 baseline | Macro-F1 Qwen | Macro-F1 локальной модели | Accuracy локальной модели |
|---|---:|---:|---:|---:|---:|---:|
| Первые 3 реплики | 100 | 74 / 25 / 1 | 0,284 | 0,557 | **0,569** | 87,0% |
| Первые 8 реплик | 32 | 16 / 6 / 10 | 0,222 | 0,680 | **0,847** | 87,5% |

| Первые реплики | Диалоги с доступным окном | Покрытие | negative / neutral / positive по модели |
|---|---:|---:|---:|
| 1 | 1 829 | 100% | 727 / 1 102 / 0 |
| 2 | 1 829 | 100% | 1 153 / 675 / 1 |
| 3 | 1 829 | 100% | 1 137 / 691 / 1 |
| 4 | 1 829 | 100% | 1 110 / 710 / 9 |
| 6 | 1 822 | 99,6% | 947 / 623 / 252 |
| 8 | 1 031 | 56,4% | 449 / 299 / 283 |
| 10 | 379 | 20,7% | 151 / 93 / 135 |

## Воспроизведение и интеграция

После установки зависимостей проекта запустите команды из корня репозитория.

```bash
uv run --locked python -m scripts.sentiment train
uv run --locked python -m unittest discover -s tests -p test_sentiment.py
uv run --locked python -m scripts.sentiment predict \
  --turn "My mobile data keeps dropping, and it is interrupting my work." \
  --turn "I restarted the phone twice. It still doesn't work."
```

Отдельной командой можно выгрузить предсказания по всем доступным окнам каждого диалога.

```bash
uv run --locked python -m scripts.sentiment predict-corpus --output /tmp/sentiment_predictions.csv
```

```bash
uv run --no-project --python 3.12 \
  --with numpy==2.3.3 --with scipy==1.16.2 --with scikit-learn==1.7.2 \
  --with joblib==1.5.2 --with threadpoolctl==3.6.0 \
  python -m scripts.sentiment train
```

В общем пайплайне загрузите классификатор один раз и переиспользуйте его в ходе диалога.

```python
from src.components.sentiment import SentimentClassifier

classifier = SentimentClassifier()
result = classifier.predict(customer_turns=["I'd like to check my roaming options."])
```