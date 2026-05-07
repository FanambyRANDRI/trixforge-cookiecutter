# {{cookiecutter.project_name}}

**Author:** {{cookiecutter.author_name}}  
**Description:** {{cookiecutter.description}}

## Structure

```
{{cookiecutter.project_slug}}/
├── app/                    # Streamlit app
├── data/
│   ├── raw/                # Original, immutable data
│   ├── processed/          # Cleaned & split data
│   └── external/           # Third-party data
├── experiments/
│   ├── logs/               # Training logs
│   └── mlruns/             # MLflow runs
├── notebooks/              # Exploratory analysis
├── src/
│   ├── config/             # config.yaml + loader
│   ├── data/               # Ingestion & preprocessing
│   ├── models/             # Train, evaluate, predict
│   ├── pipelines/          # End-to-end pipelines
│   └── utils/              # Logger, exceptions, helpers
└── tests/                  # Pytest test suite
```

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Install the project as a package (enables src imports)
pip install -e .

# Run the full training pipeline
python src/pipelines/training_pipeline.py path/to/data.csv

# Launch the Streamlit app
streamlit run app/app.py

# Run tests
pytest
```

## Experiment Tracking

MLflow is pre-configured. After training, start the UI with:

```bash
mlflow ui --backend-store-uri experiments/mlruns
```

