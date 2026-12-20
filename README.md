# MLOps: предсказание цены жилья

Предсказание цены жилья Inside Airbnb в Лондоне по характеристикам объявления.
Источник: `s3://mlops26-course-bucket/prepared/listings.csv`, Яндекс Object Storage.

Обучение: срезы за март и июнь 2026 года. Тест: сентябрь 2026 года.
Полные дубликаты удаляются. `listing_id` и `snapshot_date` используются для
проверки данных и разделения выборок. В модель передаются 10 характеристик жилья.

## Запуск

Python 3.13. Команды выполняются из корня репозитория.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebooks.txt
cp .env.example .env
```

В `.env` заполните `AWS_ACCESS_KEY_ID` и
`AWS_SECRET_ACCESS_KEY` выданными значениями. Для чтения объекта требуется
право `s3:GetObject`. Адрес задают `S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`,
`S3_BUCKET` и `S3_KEY`; значения для учебного бакета указаны в `.env.example`.

```bash
set -a
source .env
set +a
jupyter lab
```

Откройте `01_training.ipynb` и выполните все ячейки сверху вниз.
`02_pipeline.ipynb` запускается самостоятельно и сохраняет `artifacts/model.pkl`.
В Jupyter выберите ядро окружения `.venv`.
Выполнение обоих ноутбуков из терминала:

```bash
jupyter nbconvert --execute --to notebook --inplace 01_training.ipynb 02_pipeline.ipynb
```

Загрузчик обращается к S3 напрямую. Окружение, локальные данные, артефакты и
файлы с ключами исключены из Git через `.gitignore`.

## Docker Batch

Заполните `.env`, как описано выше. Запуск обучения:

```bash
docker compose up --build --exit-code-from train train
```

Сервис `train` читает S3, обучает Pipeline, выводит тестовые метрики и
завершается с кодом 0. Модель сохраняется в `/models/model.pkl` внутри
именованного volume `models` и остаётся доступной после завершения контейнера.
В образ копируются зависимости и Python-код; параметры S3 передаются из `.env`
при запуске контейнера.

Тот же скрипт можно запустить в `.venv` после загрузки переменных из `.env`:

```bash
python -m mlops.train --model-path artifacts/model.pkl
```

## Docker API

```bash
docker compose up --build
```

Compose сначала запускает обучение. После его успешного завершения `api`
загружает Pipeline из того же volume. API доступен на `localhost`,
порт по умолчанию 8000; `API_PORT` в `.env` задаёт другой порт.
Volume подключён к API для чтения.

В другом терминале отправьте пакет из двух объявлений:

```bash
curl --noproxy '*' --fail-with-body "http://$(docker compose port api 8000)/predict" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/predict.json
```

Ответ содержит `predictions` в порядке входных `instances`, в исходной шкале цены.
Для `bathrooms`, `bedrooms`, `beds` и `minimum_nights` допустим `null`;
остальные поля обязательны. Схема запроса доступна по пути `/docs`.

## MLflow

С настроенными переменными S3 выполните:

```bash
python -m pip install -r requirements-mlflow.txt
jupyter nbconvert --execute --to notebook --inplace 03_mlflow.ipynb
```

Ноутбук сравнивает три конфигурации Random Forest. Параметры, тестовые метрики
и Pipeline сохраняются локально в `artifacts/mlflow`; таблица сравнения остаётся
в ноутбуке. Проверяется загрузка модели из артефакта MLflow.

## Тесты

```bash
python -m pip install -r requirements-test.txt
pytest
```

Тесты используют синтетические данные и mock S3. Pipeline обучается на восьми
строках с пятью деревьями; API проверяется через FastAPI TestClient.

## CI

GitHub Actions устанавливает Python 3.13 и `requirements-test.txt`, затем запускает
`pytest` при `push` и `pull_request`.

## Streamlit

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

Загрузите два CSV со столбцом `prediction` или выберите готовый пример.
Приложение показывает статистики, гистограмму и накопленную долю для обеих выборок.
CSV должны содержать конечные числовые предсказания.

Примеры содержат по 500 предсказаний Pipeline ДЗ1: июньский срез (обучение)
и сентябрьский (тест). Приложение читает CSV локально.

## Файлы

- `01_training.ipynb`: чтение S3, анализ данных, сравнение моделей и тестовые метрики.
- `02_pipeline.ipynb`: обучение Pipeline, сохранение через pickle и проверка загрузки.
- `03_mlflow.ipynb`: эксперименты MLflow и сравнение параметров модели.
- `tests/`: чтение и подготовка данных, Pipeline, сериализация и API.
- `.github/workflows/tests.yml`: запуск тестов в GitHub Actions.
- `app.py`, `examples/predictions_*.csv`: анализ и сравнение предсказаний в Streamlit.
- `mlops/data.py`: чтение, проверка данных, удаление дублей и временное разбиение.
- `mlops/model.py`: преобразования, модели, метрики и сохранение Pipeline.
- `mlops/train.py`: обучение и оценка из командной строки.
- `mlops/api.py`: пакетный POST `/predict` и загрузка Pipeline при старте.
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml`: образы и сервисы с общим volume модели.
- `examples/predict.json`: пример запроса к API.
- `requirements.txt`: зависимости общего кода; `requirements-notebooks.txt`: окружение ноутбуков.
- `requirements-api.txt`: зависимости API.

## Результаты

Из 20 151 строки удалены 960 полных дублей. Обучение содержит 12 570 строк,
тест 6 621. Объявления могут повторяться между датами: оценивается прогноз
будущих цен, включая уже известные объекты.

Модель выбрана по MAE на июне после обучения на марте. Затем она переобучена
на марте и июне. Пропуски заполняются медианой, категории кодируются
OneHotEncoder. Преобразования обучаются на тренировочной части.
Выбросы цены сохранены. Логарифмирование цели входит в модель;
метрики и предсказания возвращаются в исходной шкале цены.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| Медианный прогноз | 145,335 | 474,305 | −0,025 |
| Random Forest с log1p(price) | 67,951 | 370,024 | 0,376 |

Каждый раздел ДЗ разрабатывается в отдельной ветке и добавляется в `main`
через pull request.
