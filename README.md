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

The email data come from four collections of the Phishing Email
Curated Datasets on Zenodo (https://doi.org/10.5281/zenodo.8339691):
TREC_05 and SpamAssassin (ham, spam), Nazario (phishing) and
Nigerian_Fraud (financial_scam).

Three files are stored as ZIP archives because of GitHub's 100 MB
file limit. Unzip them in place before running the scripts:

```text
Code/data/raw/TREC_05.csv.zip             -> Code/data/raw/TREC_05.csv
Code/data/processed/email_train.csv.zip   -> Code/data/processed/email_train.csv
Code/data/processed/email_multiclass.csv.zip -> Code/data/processed/email_multiclass.csv
```

The processed splits are already included, so this step can be
skipped unless you want to rebuild them.

| Script | Description |
|---|---|
| 03_prepare_email.py | Merges the four email collections into one file (`email_multiclass.csv`). |
| 06_clean_split_email.py | Keeps subject + body, replaces URLs, emails, numbers and years with `<URL>`, `<EMAIL>`, `<NUM>`, `<YEAR>`, removes duplicates and conflicting labels, and creates the stratified 80/10/10 split (seed 42). |
| 07_augment_email_train.py | Benign-text augmentation: copies 30% of the spam, phishing and financial-scam training emails with 20-60 words of normal email text added (`email_train_aug.csv`). |
| 05_validate_datasets.py | Read-only quality checks of the cleaned datasets. |

Run order: `03_prepare_email.py` -> `06_clean_split_email.py` ->
`07_augment_email_train.py` (optional: `05_validate_datasets.py`).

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

Four classes: ham, spam, phishing, financial_scam. Every
script tunes on the validation split; add `--final` to evaluate
once on the test split.

| Script | Description |
|---|---|
| eval_utils.py | Shared metrics, confusion matrices and result files. |
| 02_email_tfidf_lr.py | TF-IDF + Logistic Regression baseline (`--augmented` trains on the benign-text augmented data). |
| email_bilstm.py | BiLSTM with mean + max pooling. |
| email_bilstm_glove.py | BiLSTM initialised with GloVe vectors (`--glove <path to glove.6B.100d.txt>`, `--augmented`, `--cross-source`). |
| 03_email_bert.py | Fine-tuned DistilBERT. |
| 05_email_bert_augmented.py | DistilBERT trained with typo/leetspeak noise augmentation (used in the app). |
| 04_email_robustness.py | Noise robustness test: DistilBERT vs TF-IDF under typos, leetspeak, synonyms, character splits and raw URLs. |
| email_robustness_2.py | Robustness of TF-IDF and the BiLSTMs, including the benign-text prefix attack. |
| predict.py | Inference API used by the app and the explainability scripts. |

Example run order (from the repository root):

```bash
python Code/src/models/Emails/02_email_tfidf_lr.py
python Code/src/models/Emails/email_bilstm.py
python Code/src/models/Emails/email_bilstm_glove.py --glove Code/data/raw/glove/glove.6B.100d.txt
python Code/src/models/Emails/03_email_bert.py
python Code/src/models/Emails/05_email_bert_augmented.py
python Code/src/models/Emails/04_email_robustness.py
python Code/src/models/Emails/email_robustness_2.py
```

GloVe vectors can be downloaded with
`Code/src/models/Message/03_download_glove.py`.
Results are written to `Code/results/email/`.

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

### Email Model Weights

The TF-IDF and BiLSTM email models are included in the repository
(`Code/models/`). The two DistilBERT models are too large for GitHub:

[Download Email Model Weights](https://drive.google.com/drive/folders/1tOSraD4XNiCEIrx7rk3PB5EPvDI38qhD?usp=drive_link)

Download the `email_bert` and `email_bert_aug` folders and place
them as follows:

```text
Code/models/
├── email_tfidf_logreg.joblib        (in repository)
├── email_tfidf_logreg_aug.joblib    (in repository)
├── email_bilstm.pt                  (in repository)
├── email_bilstm_glove.pt            (in repository)
├── email_bilstm_glove_aug.pt        (in repository)
├── email_bert/
│   ├── config.json
│   ├── finbuddy_config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── email_bert_aug/
    └── (same files as email_bert/)
```

### RAG Assistant

Install the extra libraries before opening FinBuddyChat:

```bash
python -m pip install -r Code/src/rag/requirements_rag.txt
```

The knowledge base is included in `Code/src/rag/data/`. On first
use the assistant downloads its local models from Hugging Face
(Qwen2.5-1.5B-Instruct, bge-small-en-v1.5 and an NLI cross-encoder),
which takes a few minutes.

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