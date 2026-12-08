"""Interactive email classification using the FinBuddy email prediction API
(src/models/Emails/predict.py). Same layout and behaviour as sms_page.py."""
from pathlib import Path
import hashlib
import importlib.util
import re
import unicodedata

import altair as alt
import pandas as pd
import streamlit as st

CODE_DIR = Path(__file__).resolve().parents[1]
PREDICT_FILE = CODE_DIR / 'src' / 'models' / 'Emails' / 'predict.py'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
LABEL_TEXT = {'ham': 'Ham', 'spam': 'Spam', 'phishing': 'Phishing',
              'financial_scam': 'Financial scam'}
MODEL_NAMES = {
    'bert_aug': 'DistilBERT + augmentation (recommended)',
    'bert': 'DistilBERT',
    'logreg': 'TF-IDF + Logistic Regression',
    'logreg_aug': 'TF-IDF + Logistic Regression + augmentation',
    'glove': 'BiLSTM + GloVe',
    'glove_aug': 'BiLSTM + GloVe + augmentation',
    'bilstm': 'BiLSTM',
    'all': 'Compare all available models',
}
ADVICE = {
    'phishing': 'Do not click links or open attachments. Log in to your account only through '
                'the official website or app, never through a link in the email.',
    'financial_scam': 'Never send money, gift cards or bank details to someone you only know by '
                      'email. Offers of large sums or inheritances are classic advance-fee scams.',
    'spam': 'Do not reply or buy anything. Mark it as spam; avoid "unsubscribe" links '
            'in emails you do not trust.',
}
EXAMPLES = {
    'Normal work email': ('Meeting notes', 'Hi team, attached are the notes from today\'s '
                          'meeting. Please send me your comments by Friday. Thanks, John'),
    'Suspicious account email': ('Urgent: account suspended', 'Dear customer, your bank account '
                                 'has been suspended. Verify your login details within 24 hours '
                                 'at http://secure-update.co or your account will be closed.'),
    'Money transfer offer': ('Confidential business proposal', 'Dear friend, I am the widow of a '
                             'late minister. I need your help to transfer USD 15,000,000 to '
                             'your bank account. You will receive 30 percent. Reply with your '
                             'full name and bank details.'),
    'Promotional spam': ('Special offer just for you', 'Lowest prices on meds! Buy now and save '
                         '80%. Click here to order. To be removed from our list reply remove.'),
}


@st.cache_resource
def email_api():
    """Load predict.py under its own module name: the SMS page also has a module
    called `predict`, and importing both as `predict` would mix them up."""
    spec = importlib.util.spec_from_file_location('finbuddy_email_predict', PREDICT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def available_models():
    api = email_api()
    return [m for m in MODEL_NAMES if m == 'all' or
            (m in api.MODEL_FILES and api.MODEL_FILES[m].exists())]


@st.cache_resource
def load_vocabulary():
    pipeline = email_api().load_model('logreg')[0]
    return pipeline.named_steps['tfidf'].vocabulary_


def input_error(subject, body):
    text = f'{subject} {body}'
    if not text.strip():
        return 'Please enter an email first.'
    plain = re.sub(r'https?://\S+|www\.\S+|\S+@\S+', ' ', text, flags=re.I)
    if any(c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in plain):
        return ('Unsupported language or script. Please enter an English email or translate '
                'it into English first.')
    if not re.search(r'[a-zA-Z]', plain):
        return 'Please enter an email containing English words, not only numbers, links or symbols.'
    return None


def input_warning(subject, body):
    plain = re.sub(r'https?://\S+|www\.\S+|\S+@\S+', ' ', f'{subject} {body}'.lower())
    words = re.findall(r'[a-z]+', plain)
    if not words:
        return 'No recognizable English words were found.'
    vocabulary = load_vocabulary()
    known = sum(word in vocabulary for word in words)
    if known == 0 or (len(words) >= 4 and known / len(words) < 0.25):
        return 'This email contains very few familiar English words. Predictions may be unreliable.'
    if len(words) < 5:
        return 'This email is very short. Predictions are more reliable for complete emails.'
    return None


def clear_results():
    st.session_state.pop('email_results', None)


def load_example():
    subject, body = EXAMPLES[st.session_state['email_example']]
    st.session_state['email_subject'] = subject
    st.session_state['email_body'] = body
    clear_results()


def show_prediction(result):
    label = result['label']
    st.subheader(MODEL_NAMES[result['model']])
    left, right = st.columns(2)
    with left:
        if label == 'ham':
            st.success('Ham — predicted legitimate')
        else:
            st.warning(f'{LABEL_TEXT[label]} — potentially suspicious')
    right.metric('Model confidence', f"{result['confidence']:.2%}")
    st.caption('Class probabilities')
    for name in LABELS:
        score = float(result['probabilities'][name])
        st.progress(score, text=f'{LABEL_TEXT[name]}: {score:.2%}')


def render():
    st.title('Email Detection')
    st.write('Check an email for spam, phishing or financial scams with our trained NLP models.')
    st.caption('English emails only. Remove personal or financial information before pasting.')

    models = available_models()
    if len(models) <= 1:
        st.error('No email models were found in Code/models/. Add the trained model files first.')
        return
    model = st.selectbox('Select model', models, format_func=MODEL_NAMES.get,
                         key='email_model', on_change=clear_results)
    col, button_col = st.columns([3, 1])
    with col:
        st.selectbox('Example email', list(EXAMPLES), key='email_example')
    with button_col:
        st.write('')
        st.button('Use example', on_click=load_example, key='email_use_example')
    subject = st.text_input('Subject (optional)', key='email_subject', max_chars=300,
                            on_change=clear_results)
    body = st.text_area('Email text', height=220, key='email_body', max_chars=20000,
                        placeholder='Paste the email here (header lines such as From: or '
                                    'Subject: are handled automatically)...',
                        on_change=clear_results)

    error = input_error(subject, body)
    if error and (subject.strip() or body.strip()):
        st.error(error)
    warning = None
    if not error:
        try:
            warning = input_warning(subject, body)
        except Exception:
            warning = 'Vocabulary validation is unavailable. Predictions may be unreliable.'
    proceed = False
    if warning:
        st.warning(warning)
        proceed = st.checkbox('This is a meaningful email. Analyze anyway.',
                              key='email_override_' +
                                  hashlib.sha256(f'{subject}|{body}'.encode()).hexdigest())

    if st.button('Analyze Email', type='primary', key='email_analyze',
                 disabled=bool(error or (warning and not proceed))):
        clear_results()
        try:
            api = email_api()
            names = [m for m in models if m != 'all'] if model == 'all' else [model]
            with st.spinner('Analyzing email...'):
                results = [api.predict(body, name, subject=subject) for name in names]
            st.session_state['email_results'] = (subject, body, model, results)
        except Exception as exc:
            st.error(f'Prediction failed: {exc}')

    saved = st.session_state.get('email_results')
    if not error and saved and saved[:3] == (subject, body, model) and (not warning or proceed):
        results = saved[3]
        st.divider()
        st.header('Analysis results')
        if len(results) > 1:
            table = pd.DataFrame([
                {'Model': MODEL_NAMES[r['model']], 'Prediction': LABEL_TEXT[r['label']],
                 'Confidence': f"{r['confidence']:.2%}"} for r in results])
            st.dataframe(table, hide_index=True)
            if len({r['label'] for r in results}) > 1:
                st.warning('The models disagree. Treat this prediction with caution.')
            chart_data = pd.DataFrame([
                {'Class': LABEL_TEXT[c], 'Model': MODEL_NAMES[r['model']],
                 'Probability': float(r['probabilities'][c])}
                for r in results for c in LABELS])
            chart = alt.Chart(chart_data).mark_bar().encode(
                x=alt.X('Class:N', sort=[LABEL_TEXT[c] for c in LABELS],
                        axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset('Model:N'),
                y=alt.Y('Probability:Q', scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format='%')),
                color=alt.Color('Model:N', legend=alt.Legend(orient='bottom', columns=2)),
                tooltip=['Class:N', 'Model:N', alt.Tooltip('Probability:Q', format='.2%')],
            ).properties(title='Class probabilities by model', height=350)
            st.altair_chart(chart, use_container_width=True)
            for result in results:
                with st.expander(MODEL_NAMES[result['model']]):
                    show_prediction(result)
        else:
            show_prediction(results[0])

        flagged = [r['label'] for r in results if r['label'] != 'ham']
        if flagged:
            top = max(set(flagged), key=flagged.count)
            st.info(ADVICE[top])
        st.caption('Scores are uncalibrated model outputs, not verified probabilities of fraud. '
                   'A ham prediction does not guarantee safety. The models were trained on '
                   'older public email collections, so modern emails may be harder to judge. '
                   'Long emails are truncated.')
