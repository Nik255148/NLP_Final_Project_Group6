"""FinBuddyChat: the RAG safety assistant (src/rag/rag.py) inside the app.

Two parts:
  - Ask FinBuddy: free safety questions -> SafetyAssistant.ask()
  - Explain a message: classify an SMS or email with our models, then
    SafetyAssistant.explain(message, label, top_words) gives warning signs, why it is risky
    and what to do, quoted from government sources.
Everything runs locally (no API key); the first load takes a while because the LLM is loaded.
"""
from pathlib import Path
import importlib.util
import re
import sys

import numpy as np
import streamlit as st

CODE_DIR = Path(__file__).resolve().parents[1]
RAG_FILE = CODE_DIR / 'src' / 'rag' / 'rag.py'
SMS_SOURCE = CODE_DIR / 'src' / 'models' / 'Message'
LABEL_TEXT = {'ham': 'Ham', 'spam': 'Spam', 'phishing': 'Phishing',
              'financial_scam': 'Financial scam', 'scam': 'Scam'}
SMS_MODELS = {'bert': 'BERT (recommended)', 'logreg': 'TF-IDF + Logistic Regression',
              'bilstm': 'BiLSTM + Attention', 'glove': 'BiLSTM + GloVe + Attention'}
EMAIL_MODELS = {'bert_aug': 'DistilBERT + augmentation (recommended)', 'bert': 'DistilBERT',
                'logreg': 'TF-IDF + Logistic Regression', 'glove': 'BiLSTM + GloVe',
                'glove_aug': 'BiLSTM + GloVe + augmentation', 'bilstm': 'BiLSTM'}
EXAMPLE_QUESTIONS = [
    'How can I tell if an email is a phishing attempt?',
    'Someone asked me to pay with gift cards. Is that a scam?',
    'I sent money to a scammer, what should I do now?',
]
PLACEHOLDER_WORDS = {'url', 'email', 'num', 'year'}
FILLER = set('the a an and or of to in on for is are be you your our we us it this that dear '
             'hi hello please thanks with from at by as'.split())


@st.cache_resource(show_spinner='Loading FinBuddyChat (first time can take a minute)...')
def assistant():
    spec = importlib.util.spec_from_file_location('finbuddy_rag', RAG_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SafetyAssistant()


def load_assistant():
    try:
        return assistant()
    except ImportError as exc:
        st.error(f'FinBuddyChat needs extra libraries ({exc}). Install them with '
                 '`pip install -r src/rag/requirements_rag.txt` and restart the app.')
    except Exception as exc:
        st.error(f'FinBuddyChat could not be loaded: {exc}')
    return None


def sms_api():
    """Same import as sms_page.py, so both pages share one `predict` module."""
    if str(SMS_SOURCE) not in sys.path:
        sys.path.insert(0, str(SMS_SOURCE))
    import predict
    return predict


def email_api():
    import email_page   # loads Emails/predict.py under its own name (cached)
    return email_page.email_api()


def top_words(channel, text, subject, label, n=5):
    """Words pushing the TF-IDF + Logistic Regression model towards `label`
    (tf-idf value x coefficient, i.e. the exact contribution in this linear model)."""
    try:
        if channel == 'Email':
            api = email_api()
            pipe, labels, _ = api.load_model('logreg')
            text = api.prepare(text, subject)
        else:
            pipe, labels, _ = sms_api().load_model('logreg')
        vec, clf = pipe.steps[0][1], pipe.steps[-1][1]
        if label not in labels:
            return []
        k = labels.index(label)
        coef = (clf.estimators_[k].coef_[0] if hasattr(clf, 'estimators_')
                else clf.coef_[k] if clf.coef_.shape[0] > 1 else clf.coef_[0])
        x = vec.transform([text])
        contrib = x.multiply(np.asarray(coef).reshape(1, -1)).tocsr()
        names = vec.get_feature_names_out()
        order = contrib.indices[np.argsort(-contrib.data)]
        out = []
        for i in order:
            w = str(names[i])
            if contrib[0, i] <= 0 or len(out) == n:
                break
            parts = w.split()
            if (re.fullmatch(r'[a-z][a-z ]+', w) and len(w) > 2 and
                    not any(t in PLACEHOLDER_WORDS for t in parts) and
                    not all(t in FILLER for t in parts)):
                out.append(w)
        return out
    except Exception:
        return []


def available_models(channel):
    """Only offer models whose files are present (the SMS BERT/BiLSTM files may be missing)."""
    try:
        if channel == 'Email':
            files = email_api().MODEL_FILES
            return {k: v for k, v in EMAIL_MODELS.items() if k in files and files[k].exists()}
        cfg = sms_api().config
        paths = {'bert': cfg.BERT_PATH, 'logreg': cfg.LOGREG_PATH,
                 'bilstm': cfg.BILSTM_PATH, 'glove': cfg.GLOVE_BILSTM_PATH}
        return {k: v for k, v in SMS_MODELS.items() if Path(paths[k]).exists()}
    except Exception:
        return {}


def classify(channel, text, subject, model):
    if channel == 'Email':
        return email_api().predict(text, model, subject=subject)
    return sms_api().predict(text, model)


def show_sources(out):
    if out.get('sources'):
        st.caption('Sources')
        for s in out['sources']:
            st.markdown(f"[{s['n']}] {s['org']}: [{s['title']}]({s['url']})")


def show_answer(out):
    st.markdown(out['answer'].replace('\n', '  \n'))
    show_sources(out)
    st.caption(out['disclaimer'])


# ---------------------------------------------------------------- Ask FinBuddy
def ask_tab(bot):
    st.write('Ask a question about scams, phishing or keeping your money safe. Answers use only '
             'trusted US government sources (CFPB, FBI IC3, USPIS, IRS, FDIC and others).')
    history = st.session_state.setdefault('chat_history', [])
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    example = None
    for col, q in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(q, key='chat_example_' + q, use_container_width=True):
            example = q
    for role, content in history:
        with st.chat_message(role):
            if role == 'assistant':
                show_answer(content)
            else:
                st.write(content)
    question = st.chat_input('Type your question...', key='chat_input') or example
    if question:
        history.append(('user', question))
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            with st.spinner('Searching the safety documents...'):
                out = bot.ask(question)
            history.append(('assistant', out))
            show_answer(out)
    if history and st.button('Clear chat', key='chat_clear'):
        st.session_state['chat_history'] = []
        st.rerun()


# ----------------------------------------------------------- Explain a message
def last_result(channel):
    """The last prediction made on the SMS or Email page, if any."""
    if channel == 'SMS' and st.session_state.get('sms_results'):
        text, _, results = st.session_state['sms_results']
        return '', text, results[0]
    if channel == 'Email' and st.session_state.get('email_results'):
        subject, body, _, results = st.session_state['email_results']
        return subject, body, results[0]
    return None


def explain_tab(bot):
    st.write('Paste a message. FinBuddy classifies it, then explains the warning signs and what '
             'to do, quoted from the safety sources.')
    channel = st.radio('Message type', ['SMS', 'Email'], horizontal=True, key='explain_channel')
    models = available_models(channel)
    if not models:
        folder = 'Code/models/message/' if channel == 'SMS' else 'Code/models/'
        st.error(f'No {channel} model files were found in {folder}. Add the trained models first.')
        return
    model = st.selectbox('Model', list(models), format_func=models.get,
                         key='explain_model_' + channel)
    previous = last_result(channel)
    if previous and st.button(f'Use my last {channel} check', key='explain_last_' + channel):
        st.session_state['explain_subject_' + channel] = previous[0]
        st.session_state['explain_text_' + channel] = previous[1]
    subject = ''
    if channel == 'Email':
        subject = st.text_input('Subject (optional)', key='explain_subject_Email', max_chars=300)
    text = st.text_area('Message', height=180, key='explain_text_' + channel, max_chars=20000,
                        placeholder='Paste the message here...')
    st.caption('English only. Remove personal or financial information before pasting.')

    if st.button('Classify and explain', type='primary', key='explain_go',
                 disabled=not (text.strip() or subject.strip())):
        try:
            with st.spinner('Classifying...'):
                result = classify(channel, text, subject, model)
                words = top_words(channel, text, subject, result['label'])
            with st.spinner('Looking up guidance...'):
                full = f'{subject}\n{text}' if subject else text
                out = bot.explain(full, result['label'], top_words=words or None)
            st.session_state['explain_result'] = (channel, model, subject, text, result, words, out)
        except Exception as exc:
            st.error(f'Could not explain this message: {exc}')

    saved = st.session_state.get('explain_result')
    if saved and saved[:4] == (channel, model, subject, text):
        _, _, _, _, result, words, out = saved
        st.divider()
        label = result['label']
        left, right = st.columns(2)
        if label == 'ham':
            left.success(f'{LABEL_TEXT[label]} — predicted legitimate')
        else:
            left.warning(f'{LABEL_TEXT.get(label, label)} — potentially suspicious')
        right.metric(f'Confidence ({models[model]})', f"{result['confidence']:.2%}")
        show_answer(out)
        if words:
            st.caption('"Words that influenced the classifier" come from the TF-IDF + Logistic '
                       'Regression model (tf-idf x coefficient), whichever model made the prediction.')


def render():
    st.title('FinBuddyChat')
    st.caption('Local RAG assistant: retrieval (FAISS + BM25) over government safety pages, a '
               'small local LLM, and a source check that drops unsupported sentences. '
               'Nothing you type leaves this computer.')
    bot = load_assistant()
    if bot is None:
        return
    ask, explain = st.tabs(['Ask FinBuddy', 'Explain a message'])
    with ask:
        ask_tab(bot)
    with explain:
        explain_tab(bot)
