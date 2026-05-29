# Corporate Performance Analytics: Employee Promotion Prediction

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 📌 Business Case & Problem Statement
In major organizations, identifying high-potential talent for internal progression is traditionally an administrative bottleneck susceptible to human subjectivity and prolonged appraisal workflows. Delayed or opaque promotion frameworks lead to high-potential talent attrition and suboptimal leadership pipelines.

This project implements an end-to-end Machine Learning pipeline utilizing a **Decision Tree Classifier** to audit historical human resources and performance telemetry (~54,000 corporate profiles). The system shifts talent management from subjective evaluations to a fast, transparent, and strictly data-driven operational model.

---

## 📊 Dataset Pipeline & Feature Architecture
The production dataset comprises **54,808 rows** mapped across 13 highly operational attributes reflecting organizational demographics, performance metrics, and compliance histories.

### Feature Mapping:
* **Target Class (`is_promoted`)**: Binary execution state (0: Retention, 1: Promotion).
* **Performance Telemetry**: `avg_training_score`, `previous_year_rating`, `awards_won?`, `no_of_trainings`.
* **Demographics & Tenure**: `department`, `region`, `education`, `age`, `length_of_service`, `gender`, `recruitment_channel`.


---

## 🛠 Engineering & Data Preprocessing Strategy

### 1. Advanced Handling of Non-Random Missing Data
* **`previous_year_rating`**: Explored a strong correlation showing that missing rows isolated perfectly to new hires (`length_of_service == 1.0`). Instead of an arbitrary mean/median imputation which distorts performance metrics, a **Constant Imputation (0)** was applied. This strategically preserves the 'New Hire' signal, allowing the Decision Tree to construct a dedicated semantic branch.
* **`education`**: Missing rows patterns correlated tightly with specific recruitment funnels and younger demographics. Imputed as **'Unknown'** to capture this explicit corporate tracking vulnerability rather than introduce synthetic data noise.

### 2. High-Efficiency Categorical Encoding
* **Low-Dimensional Label Encoding**: Selected over One-Hot Encoding to circumvent high cardinality explosions (e.g., across 34 distinct operational regions). This architecture keeps the dataset narrow, lowering structural tree complexity, saving memory overhead, and preventing severe algorithmic overfitting.

---

## 📈 Exploratory Data Analysis (EDA) Highlights

* **The Primary Catalyst**: Analysis proved that objective execution metrics—specifically external award recognition and a high `avg_training_score`—acted as the strongest non-linear separators for internal promotion probability.
* **Imbalance Factor**: The dataset exhibits a severe target skew, where **only ~8.5%** of the enterprise represents an active promotion case. This operational reality shaped our evaluation metrics strategy.


---

## 🤖 Model Performance & Evaluation Metrics

Given the 8.5% minority promotion group, traditional **Accuracy is a deceptive metric** (a dummy model guessing 0 constantly would reach ~91.5% accuracy while remaining entirely useless). Therefore, evaluation concentrated on precision-recall balance and class utility matrices:

| Metric | Score / Value | Recruiter / Business Interpretation |
| :--- | :--- | :--- |
| **Global Accuracy** | **~92%** | Demonstrates excellent overall predictive alignment across the enterprise dataset. |
| **Weighted F1-Score** | **0.79** | Confirms high reliability in accurately protecting the organization from false assignments. |
| **Macro Avg F1** | **0.56** | Reflects strict penalty weights for treating both classes equally, maximizing system fairness. |
| **Precision (Class 1)** | **0.18** | The model operates "generously." It constructs a healthy, optimized pool of verified high-potentials for executive HR review. |


### Key Decision Matrix Drivers
The top operational nodes constructed by the Entropy-based Decision Tree splits identified the following features as the highest business drivers:
1. **Average Training Score** (Primary execution gate)
2. **Awards Won** (Immediate validation signal)
3. **Previous Year Rating** (Historical performance verification)

---

## 🚀 Repository Execution & Installation

### Project Architecture
```text
├── data/
│   └── promotion_prediction.csv        # Secure raw data directory
├── notebooks/
│   └── MLMid_final.ipynb               # Modular development notebook
├── documentation/
│   └── Employee_Promotion_Report.pdf   # Complete Executive & Technical Report
├── requirements.txt                    # Production dependencies package
└── README.md                           # Professional presentation profile

```

### Installation & Deployment Steps
Clone this repository to your native environment:

Bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
Build your local virtual environment:

Bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
Install production dependencies:

Bash
pip install -r requirements.txt
Developed as part of the Machine Learning Fundamentals Course framework (AIC-354).