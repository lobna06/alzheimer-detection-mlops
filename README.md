# Alzheimer's disease detection with an MLOps pipeline

> Binary classification of Alzheimer's disease from patient clinical data, packaged as a reproducible ML pipeline: modular training code, hyperparameter search, MLflow experiment tracking and a FastAPI prediction service with a React front end.

**Team project**, ESPRIT (Data Science specialisation), 2025. Fork of the team repository, maintained by [@lobna06](https://github.com/lobna06).
Each team member owned one model on a dedicated branch; the results below come from the team's shared comparison.

---

## The problem

Early detection of Alzheimer's disease relies on many clinical, lifestyle and cognitive indicators. The goal was to compare classic ML classifiers on a tabular patient dataset and to wrap the best one in a pipeline that can be retrained, tracked and queried through an API, rather than leaving it in a notebook.

## Dataset

- `alzheimers_disease_data.csv`: **2,149 patient records × 35 columns** (demographics, lifestyle, medical history, clinical measurements, cognitive and functional assessments).
- Target: `Diagnosis` (0 = no Alzheimer's, 1 = Alzheimer's).
- Split: 80 / 20 train / test (`random_state=40`).

## Model comparison (team results)

All models are tuned with `GridSearchCV` (5-fold, F1 scoring) inside a Scikit-learn pipeline. Source: [`results/results.csv`](results/results.csv).

| Model | Owner branch | Train acc. | Test acc. | Test F1 |
|---|---|---|---|---|
| **Decision Tree** | `lobna_DECESION_TREE` (**me**) | 0.963 | **0.951** | **0.934** |
| Random Forest | `aziz_RANDOM_FOREST` | 1.000 | 0.949 | 0.929 |
| AdaBoost | `lina_ADBOOST` | 0.937 | 0.940 | 0.920 |
| Logistic Regression | `bilel_LOGISTIC_REGRESSION` | 0.846 | 0.816 | 0.744 |
| Support Vector Machine | `nesrine_SVM` | 0.849 | 0.812 | 0.741 |
| K-Nearest Neighbors | `hazem_KNN` | 0.827 | 0.753 | 0.613 |

The tuned Decision Tree gave the best test accuracy and F1, with a small train/test gap, while Random Forest fits the training set perfectly (1.000) for a slightly lower test score.

## My contribution

- Owned the **Decision Tree** model: on my branch, the pipeline trains and tunes only this model, with a `max_depth` grid of `[3, 5, 7, None]`.
- Ran the training and reported its results (test accuracy 0.951, F1 0.934) for the team comparison.

The pipeline structure, MLflow integration, FastAPI service and React front end were built by the team, mainly on the `main` branch.

## Pipeline

```mermaid
flowchart LR
    D[(CSV dataset)] --> P[prepare_data<br/>split + preprocessing]
    P --> T[train_model<br/>GridSearchCV, 5-fold, F1]
    T --> E[evaluate_model<br/>accuracy, F1]
    T --> ML[(MLflow<br/>params, metrics, models)]
    E --> R[results/results.csv]
    T --> M[models/*.joblib]
    M --> API[FastAPI<br/>/predict /retrain /health]
    API --> UI[React front end]
```

| Endpoint | Purpose |
|---|---|
| `GET /` | API information |
| `POST /predict` | Predict the diagnosis for one patient (JSON) |
| `POST /retrain` | Retrain the model and save the new version |
| `GET /health` | Service health check |

## Tech stack

`Python` `Scikit-learn` `Pandas` `MLflow` `FastAPI` `Pydantic` `joblib` `Makefile` `React` `TypeScript` `Vite` `Tailwind CSS`

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

make prepare     # load and split the data
make train       # train and evaluate (results/results.csv, models/)
make api         # start the FastAPI service, docs at http://localhost:8000/docs
```

Example request with the provided sample:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json
```

Other targets: `make runall`, `make lint`, `make format`, `make security`, `make ci`, `make clean`, `make help`.
Full setup notes (WSL, MLflow server, front end) are in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md), [`QUICK_START.md`](QUICK_START.md) and [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

## Repository layout

```
main.py, model_pipeline.py   CLI entry point and pipeline functions
src/                         data loading, preprocessing, model definitions
app.py, api_client.py        FastAPI service and test client
frontend/                    React + TypeScript front end
results/, models/            training outputs
alzheimers_project.ipynb     original exploration notebook
```

## Credits

Team project by Hazem, Aziz, Bilel, Lina, Nesrine and Lobna (ESPRIT). Original repository by [@hazicore](https://github.com/hazicore).
