# NLP_Final_Project_Group6
## Pretrained SMS Models

The pretrained SMS classification models are stored in Google Drive rather than GitHub due to file size limitations.

**[Download SMS Model Weights](https://drive.google.com/drive/folders/170T0cFXjfu7vrdS7orqUVTpFrsICxYEr?usp=drive_link)**

Download the files and preserve the following directory structure:

```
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

After downloading the models and installing the required dependencies, launch the FinBuddy application from the repository root:

```bash
python -m streamlit run Code/app/app.py
```

The pretrained SMS models allow inference without retraining. The augmented models are provided for reproducing the noise augmentation experiments. The email and RAG components may require additional artifacts.