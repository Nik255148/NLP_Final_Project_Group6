# FinBuddy — NLP Final Project Group 6

## Project Overview

FinBuddy is an AI-powered financial safety application that
uses Natural Language Processing (NLP) to detect potentially
fraudulent communications and provide financial safety guidance.

The project integrates classical machine learning, deep learning,
transformer-based models, Explainable AI (XAI), and
Retrieval-Augmented Generation (RAG) into a unified application.

## Main Components

| Component | Description |
|---|---|
| SMS Detection | Classifies SMS messages as ham, spam, phishing, or scam. |
| Email Detection | Identifies suspicious and potentially fraudulent emails. |
| Explainable AI | Explains classification decisions using LIME and SHAP. |
| Financial Safety Assistant | Uses RAG to provide information and guidance about financial threats. |
| Streamlit Application | Integrates all components into a unified user interface. |

## Project Objectives

- Detect fraudulent and suspicious communications.
- Compare classical and deep learning NLP approaches.
- Evaluate model performance and robustness.
- Improve transparency through explainable AI.
- Provide accessible financial safety guidance.
- Integrate the developed components into an interactive application.

## Repository Structure

```text
NLP_Final_Project_Group6/
├── Group-Proposal/
├── Final-Group-Project-Report/
├── Final-Group-Presentation/
├── Code/
│   ├── app/
│   ├── data/
│   ├── models/
│   ├── results/
│   ├── src/
│   │   ├── preprocessing/
│   │   ├── models/
│   │   │   ├── Message/
│   │   │   └── Emails/
│   │   └── explainability/
│   └── requirements.txt
├── Individual project folders
└── README.md
```

| Directory | Description |
|---|---|
| Group-Proposal | Group project proposal. |
| Final-Group-Project-Report | Final group report. |
| Final-Group-Presentation | Final presentation. |
| Code | Integrated project implementation. |
| Code/app | Streamlit application interfaces. |
| Code/data | Raw and processed datasets. |
| Code/models | Trained model artifacts. |
| Code/results | Experimental results and visualizations. |
| Code/src | Data preprocessing, modeling, and explainability scripts. |
| Individual project folders | Individual reports and source code contributions. |

## Technologies and Methods

The project uses:

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- TF-IDF and Logistic Regression
- BiLSTM with Attention
- GloVe word embeddings
- BERT
- LIME and SHAP
- Retrieval-Augmented Generation
- Streamlit
- Matplotlib and Seaborn

## Installation

Clone the repository:

```bash
git clone https://github.com/Nik255148/NLP_Final_Project_Group6.git
cd NLP_Final_Project_Group6
```

Install the project dependencies:

```bash
python -m pip install -r Code/requirements.txt
```

GPU acceleration is recommended for training deep learning
and transformer-based models.

Additional dependencies and configuration may be required
for individual components.

## Project Workflow

The general execution order is:

1. Download and prepare the datasets.
2. Clean and preprocess SMS and email data.
3. Create training, validation, and test datasets.
4. Train the classification models.
5. Evaluate and compare model performance.
6. Conduct robustness and augmentation experiments.
7. Generate LIME and SHAP explanations.
8. Prepare the RAG knowledge sources and retrieval system.
9. Launch the integrated FinBuddy application.

Pretrained models can be used instead of retraining.

## Data Preprocessing

Location: `Code/src/preprocessing/`

The preprocessing pipeline prepares the SMS and email datasets
for model development.

The main tasks include:

- Data cleaning and normalization
- Label standardization
- Duplicate removal
- Dataset merging
- Training, validation, and test splitting
- Data quality and leakage checks
- Data augmentation where applicable

### SMS Preprocessing

| Script | Description |
|---|---|
| 01_prepare_sms_main.py | Prepares the main SMS dataset. |
| 02_prepare_scam_shield.py | Prepares the Scam Shield dataset. |
| 03_merge_sms.py | Merges the SMS datasets. |
| 04_split_sms.py | Creates stratified dataset splits. |
| 05_check_sms_splits.py | Validates dataset splits. |
| 06_check_sms_encoding.py | Checks text encoding. |

Run the SMS preprocessing scripts in the numerical order shown.

### Email Preprocessing

| Script | Description |
|---|---|
| 03_prepare_email.py | Prepares email data. |
| 04_split_email.py | Creates email dataset splits. |
| 05_validate_datasets.py | Performs dataset validation. |
| 06_clean_split_email.py | Cleans email data splits. |
| 07_augment_email_train.py | Augments email training data. |

## Classification Models

The classification components use machine learning and deep
learning methods to detect suspicious communications.

### SMS Classification

Location: `Code/src/models/Message/`

Execute the training scripts in numerical order, followed by
evaluation and experimental analysis.

Use `--train` when training the BERT model.

### Email Classification

Location: `Code/src/models/Emails/`

The email classification component uses NLP models to identify
suspicious email communications.

The workflow includes email preprocessing, feature
representation, model training, evaluation, and inference.

## Explainable AI

Location: `Code/src/explainability/`

LIME and SHAP provide explanations for SMS and email
classification predictions.

| Script | Description |
|---|---|
| 01_sms_lime.py | SMS LIME explanations. |
| 02_sms_shap.py | SMS SHAP explanations. |
| 03_compare_explanations.py | SMS explanation comparison. |
| 04_email_lime.py | Email LIME explanations. |
| 05_email_shap.py | Email SHAP explanations. |
| 06_email_compare_explanations.py | Email explanation comparison. |
| email_xai_common.py | Shared email explanation utilities. |

Generate LIME and SHAP explanations before running the
corresponding comparison scripts.

## Retrieval-Augmented Generation

The FinBuddy financial safety assistant uses RAG to provide
information about scams, phishing, fraud prevention, and
financial safety.

The general RAG workflow consists of:

1. Knowledge source preparation.
2. Document processing and indexing.
3. Retrieval of relevant information.
4. Context-based response generation.
5. Integration with the Streamlit application.

## Pretrained Models

Large model artifacts are stored externally because of
GitHub file size limitations.

### SMS Model Weights

[Download SMS Model Weights](https://drive.google.com/drive/folders/170T0cFXjfu7vrdS7orqUVTpFrsICxYEr?usp=drive_link)

Preserve the following directory structure:

```text
Code/models/message/
├── sms_tfidf_logreg.joblib
├── sms_bilstm_attention_v3.pt
├── sms_bilstm_glove_v4.pt
├── sms_bert_v1/
│   └── best_model/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
└── sms_bert_augmented_v1/
    ├── sms_tfidf_logreg_augmented.joblib
    └── best_model/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        └── tokenizer_config.json
```

Pretrained SMS models support inference without retraining.

The email and RAG components require their corresponding
model artifacts and configuration.

## Evaluation and Experimental Results

The project evaluates classification performance using
metrics such as:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrices

Additional experiments investigate model robustness,
noise augmentation, and prediction explainability.

Experimental metrics, tables, and visualizations are stored
in the results directories.

Detailed findings are presented in the final group report
and individual reports.

## Running the Application

The Streamlit application integrates the project components.

| Script | Description |
|---|---|
| app.py | Main application and navigation. |
| sms_page.py | SMS detection interface. |
| email_page.py | Email detection interface. |
| explainability_page.py | Interactive prediction explanations. |
| assistant_page.py | Financial safety assistant. |

After installing dependencies and preparing the required
model artifacts, run the following command from the
repository root:

```bash
python -m streamlit run Code/app/app.py
```

Open the application at:

http://localhost:8501


## Academic Information

- University: The George Washington University
- Course: Generative AI & Natural Language Processing
- Instructor: Dr. Amir Jafari
- Semester: Fall 2026
- Group: 6
- Project: FinBuddy

## Disclaimer

FinBuddy is an academic research project developed for
educational purposes. Its predictions and generated responses
should not be considered professional financial or
cybersecurity advice.