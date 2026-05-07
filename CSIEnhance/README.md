# Intent Classification API

This project trains a sentence intent classifier from a CSV dataset and serves predictions through a FastAPI endpoint at `/intent`.

## Intents

- `partner_info`
- `license_info`
- `order_info`
- `other`

## Project Structure

- `data/data_shuffled.csv` - Training dataset (columns: `sentence`, `category`)
- `train_model.py` - Training + evaluation + model persistence
- `artifacts/model.joblib` - Saved pipeline artifact (generated after training)
- `main.py` - FastAPI app exposing `/intent`
- `predict.py` - Single-sentence CLI prediction helper
- `scripts/test_runner.py` - Local smoke test for API

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Train Model

```powershell
python train_model.py --data-path data/data_shuffled.csv --model-path artifacts/model.joblib
```

## Run API

```powershell
python main.py
```

API docs: `http://127.0.0.1:8000/docs`

## Test `/intent`

```powershell
python scripts/test_runner.py
```

Or call manually:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/intent" -ContentType "application/json" -Body '{"sentence":"Show billing details for keycode 27AEONLN835DD59C47A0"}'
```

## Use Your Own CSV

Your CSV must include:

- `sentence`
- `category`

Example:

```csv
sentence,category
Show billing info for keycode 5F72WRTM5B5967BF4777,license_info
How many orders did Pax8 place last month,partner_info
```

Then retrain:

```powershell
python train_model.py --data-path <your_csv_path> --model-path artifacts/model.joblib
```

