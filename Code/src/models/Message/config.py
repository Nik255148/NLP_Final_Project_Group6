from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
MODEL_DIR = BASE_DIR / 'models' / 'message'
RESULTS_DIR = BASE_DIR / 'results' / 'message'
METRICS_DIR = RESULTS_DIR / 'metrics'
FIGURES_DIR = RESULTS_DIR / 'figures'

TRAIN_PATH = PROCESSED_DIR / 'sms_train.csv'
VAL_PATH = PROCESSED_DIR / 'sms_validation.csv'
TEST_PATH = PROCESSED_DIR / 'sms_test.csv'
GLOVE_PATH = RAW_DIR / 'glove' / 'glove.6B.100d.txt'
LOGREG_PATH = MODEL_DIR / 'sms_tfidf_logreg.joblib'
BILSTM_PATH = MODEL_DIR / 'sms_bilstm_attention_v3.pt'
GLOVE_BILSTM_PATH = MODEL_DIR / 'sms_bilstm_glove_v4.pt'
BERT_DIR = MODEL_DIR / 'sms_bert_v1'
BERT_PATH = BERT_DIR / 'best_model'
AUGMENTED_BERT_DIR = MODEL_DIR / 'sms_bert_augmented_v1'
AUGMENTED_BERT_PATH = AUGMENTED_BERT_DIR / 'best_model'

SEED = 42
LABELS = ['ham', 'spam', 'phishing', 'scam']
FIGURE_DPI = 300
