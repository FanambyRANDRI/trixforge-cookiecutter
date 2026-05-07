# 🚀 TrixForge

![Python](https://img.shields.io/badge/python-3.11-blue)
![ML](https://img.shields.io/badge/focus-machine_learning-purple)
![Status](https://img.shields.io/badge/status-active-success)

> A clean, reusable, and production-ready Data Science system for building, experimenting, and shipping ML projects.

---

## 🧠 Why TrixForge?

Most data science projects start messy:
- notebooks everywhere  
- no reproducibility  
- hard to scale  

TrixForge fixes that.

It provides a structured, repeatable workflow for:
- 🔬 Experimentation  
- ⚙️ Model training  
- 📦 Deployment-ready apps  
- 📊 Tracking and evaluation  

---

## ⚡ Features

- 📁 Clean project structure (data/, src/, app/, experiments/)
- 🧪 Built-in experiment workflow (MLflow-ready)
- 🧠 Modular ML pipeline (train / evaluate / predict)
- 🌐 Streamlit app integration
- 🔁 Cookiecutter-based project generation

---

## 🏗️ Project Structure

```
your_project/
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

---

## 🍪 Create a New Project

* Python 3.11+ required.
* Install Cookiecutter if you haven't already:

```bash
pip install cookiecutter
```

* Generate a new project:

```bash
cookiecutter https://github.com/FanambyRANDRI/trixforge-cookiecutter
```

---

## ▶️ Run a Project

```bash
pip install -r requirements.txt
pip install -e .  # enables src.* imports
python src/pipelines/training_pipeline.py data/raw/data.csv
streamlit run app/app.py
```

---

## 🔬 Workflow

1. Explore data in notebooks  
2. Move logic to src/  
3. Train via scripts  
4. Track experiments  
5. Evaluate performance  
6. Deploy via app  

---

## 🧩 Extensions

TrixForge is designed to grow with your work:

- Deep Learning (PyTorch / CNNs)
- Hybrid Models (CNN + ML)
- RAG pipelines
- Reinforcement Learning systems

---

## 🌍 Philosophy

> Build systems, not notebooks.

---

## 👤 Author

Built by Fanamby Randriamahenintsoa 
AI • Data Science • Machine Learning • Real-world impact

---

## ⭐ Contributing

Feel free to fork, improve, and adapt to your own workflow.