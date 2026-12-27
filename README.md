
# GeoConcept-XAI
### Explainable Spectral-Spatial Deep Learning for Satellite Land-Cover Classification

## 1. Project Overview

GeoConcept-XAI is an Explainable Artificial Intelligence (XAI) based satellite image classification system that uses multispectral Sentinel-2 satellite imagery to identify different land-cover categories.

The project combines spectral and spatial information using a deep learning model and provides visual explanations to understand the model's predictions.

## 2. Problem Statement

Traditional satellite image classification systems often provide predictions without explaining which spectral bands or spatial regions influenced the classification.

GeoConcept-XAI addresses this limitation by integrating spectral-spatial learning with explainability techniques to provide more interpretable land-cover classification results.

## 3. Objectives

- Classify satellite images into 10 land-cover categories.
- Utilize multispectral information from Sentinel-2 imagery.
- Develop a spectral-spatial deep learning model.
- Analyze spectral band importance.
- Generate spatial importance heatmaps.
- Evaluate explainability across 100 test images.
- Provide an interactive Streamlit dashboard.

## 4. Dataset

**Dataset:** EuroSAT

- Satellite imagery based on Sentinel-2.
- 13 spectral bands.
- 10 land-cover classes.
- Used for training, validation and testing.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning model |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Result visualization |
| Streamlit | Interactive dashboard |
| Scikit-learn | Model evaluation utilities |

## 6. Model Performance

The trained model was evaluated on 4,050 test samples.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 93.26% |
| Macro Precision | 93.04% |
| Macro Recall | 93.00% |
| Macro F1-Score | 92.99% |

## 7. Explainable AI

The project implements:

- Spectral Band Sensitivity Analysis
- Spatial Occlusion Analysis
- Individual Image Explanations
- 100-Image XAI Experiment
- Class-wise Spectral Importance
- Class-wise Spatial Importance

## 8. Dashboard Features

- Project Overview
- Image Prediction
- Model Evaluation
- Spectral Analysis
- Spatial Explainability
- 100-Image XAI Experiment
- Reports and Downloads
- About Model

## 9. Project Structure

```text
GeoConcept-XAI/
│
├── src/
│   ├── models/
│   └── data/
│
├── outputs/
│   ├── plots/
│   ├── reports/
│   ├── xai/
│   └── xai_100/
│
├── app.py
├── GeoConcept_XAI_Professional_Dashboard.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/GeoConcept-XAI.git
cd GeoConcept-XAI
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate environment

Windows:

```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the dashboard

```bash
streamlit run GeoConcept_XAI_Professional_Dashboard.py
```

## 11. Expected Outcome

The system provides:
- Automated satellite land-cover classification.
- Quantitative model evaluation.
- Spectral band importance analysis.
- Spatial explainability visualizations.
- Interactive dashboard for model interpretation.

## 12. Future Enhancements

- Testing with additional satellite datasets.
- Model optimization and generalization.
- Enhanced explainability methods.
- Improved dashboard functionality.

## 13. Project Information

**Project Name:** GeoConcept-XAI

**Domain:** Artificial Intelligence, Deep Learning, Remote Sensing and Explainable AI

**Dataset:** EuroSAT

**Framework:** PyTorch and Streamlit
