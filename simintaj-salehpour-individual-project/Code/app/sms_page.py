"""Interactive SMS classification using the existing FinBuddy prediction API."""
from pathlib import Path
import sys
import re
import hashlib
import unicodedata

import joblib

import altair as alt
import pandas as pd
import streamlit as st

MODEL_SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'models' / 'Message'
MODEL_NAMES = {
    'bert': 'BERT (recommended)',
    'logreg': 'TF-IDF + Logistic Regression',
    'bilstm': 'BiLSTM + Attention',
    'glove': 'BiLSTM + GloVe + Attention',
    'all': 'Compare all four models',
}
EXAMPLES = {
    'Normal message': 'Hi, see you tomorrow at school.',
    'Suspicious bank message': 'Your bank account has been suspended. Verify your identity immediately.',
    'Prize message': 'Congratulations! You won a gift card. Claim your prize now.',
}


@st.cache_resource
def load_vocabulary():
    model_path = MODEL_SOURCE.parents[2] / 'models' / 'message' / 'sms_tfidf_logreg.joblib'
    pipeline = joblib.load(model_path)
    return pipeline.named_steps['tfidf'].vocabulary_


def input_error(text):
    if not text.strip():
        return 'Please enter a message first.'
    plain = re.sub(r'https?://\S+|www\.\S+', ' ', text, flags=re.I)
    if any(c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in plain):
        return 'Unsupported language or script. Please enter an English message or translate it into English first.'
    if not re.search(r'[a-zA-Z]', plain):
        return 'Please enter a message containing English words, not only numbers, links or symbols.'
    return None


def clear_results():
    st.session_state.pop('sms_results', None)


def input_warning(text):
    # Ignore links when checking whether the message contains recognizable words.
    plain = re.sub(r'https?://\S+|www\.\S+', ' ', text.lower())
    words = re.findall(r"[a-z]+", plain)
    if not words:
        return 'No recognizable English words were found.'
    if len(words) == 1 and words[0] in {'hi', 'ok', 'yes', 'no', 'hey', 'bye'}:
        return None
    vocabulary = load_vocabulary()
    known = sum(word in vocabulary for word in words)
    if known == 0 or (len(words) >= 4 and known / len(words) < 0.25):
        return 'This message contains very few familiar English words. Predictions may be unreliable.'
    return None


def load_example():
    st.session_state['sms_text'] = EXAMPLES[st.session_state['sms_example']]
    st.session_state.pop('sms_results', None)


def show_prediction(result):
    label = result['label']
    st.subheader(MODEL_NAMES[result['model']])
    left, right = st.columns(2)
    with left:
        if label == 'ham':
            st.success('Ham — predicted legitimate')
        else:
            st.warning(f'{label.title()} — potentially suspicious')
    right.metric('Model confidence', f"{result['confidence']:.4%}")
    st.caption('Class probabilities')
    for name, score in result['probabilities'].items():
        st.progress(float(score), text=f'{name.title()}: {score:.4%}')


def render():
    st.title('SMS Detection')
    st.write('Analyze a text message with our trained NLP models.')
    st.caption('English messages only. Avoid entering personal or financial information.')

    model = st.selectbox('Select model', list(MODEL_NAMES), format_func=MODEL_NAMES.get,
                         key='sms_model', on_change=clear_results)
    col, button_col = st.columns([3, 1])
    with col:
        st.selectbox('Example message', list(EXAMPLES), key='sms_example')
    with button_col:
        st.write('')
        st.button('Use example', on_click=load_example)
    text = st.text_area('Enter your SMS message', height=150, key='sms_text',
                        placeholder='Paste a message here...', max_chars=10000,
                        on_change=clear_results)

    error = input_error(text)
    if error and text.strip():
        st.error(error)
    warning = None
    if not error:
        try:
            warning = input_warning(text)
        except Exception:
            warning = 'Vocabulary validation is unavailable. Predictions may be unreliable.'
    proceed = False
    if warning:
        st.warning(warning)
        proceed = st.checkbox('This is a meaningful message. Analyze anyway.',
                              key='sms_override_' + hashlib.sha256(text.encode()).hexdigest())

    if st.button('Analyze Message', type='primary', disabled=bool(error or (warning and not proceed))):
        st.session_state.pop('sms_results', None)
        if error:
            st.error(error)
        else:
            try:
                if str(MODEL_SOURCE) not in sys.path:
                    sys.path.insert(0, str(MODEL_SOURCE))
                from predict import predict
                names = [name for name in MODEL_NAMES if name != 'all'] if model == 'all' else [model]
                with st.spinner('Analyzing message...'):
                    results = [predict(text, name) for name in names]
                st.session_state['sms_results'] = (text, model, results)
            except Exception as exc:
                st.error(f'Prediction failed: {exc}')

    saved = st.session_state.get('sms_results')
    if not error and saved and saved[:2] == (text, model) and (not warning or proceed):
        results = saved[2]
        st.divider()
        st.header('Analysis results')
        if len(results) > 1:
            table = pd.DataFrame([
                {'Model': MODEL_NAMES[r['model']], 'Prediction': r['label'].title(),
                 'Confidence': f"{r['confidence']:.4%}"} for r in results
            ])
            st.dataframe(table, hide_index=True)
            if len({r['label'] for r in results}) > 1:
                st.warning('The models disagree. Treat this prediction with caution.')
            probabilities = pd.DataFrame({MODEL_NAMES[r['model']]: r['probabilities'] for r in results})
            chart_data = (probabilities.rename_axis('Class').reset_index()
                          .melt(id_vars='Class', var_name='Model', value_name='Probability'))
            chart = alt.Chart(chart_data).mark_bar().encode(
                x=alt.X('Class:N', sort=['ham', 'spam', 'phishing', 'scam'],
                        axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset('Model:N'),
                y=alt.Y('Probability:Q', scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format='%')),
                color=alt.Color('Model:N', legend=alt.Legend(orient='bottom', columns=2)),
                tooltip=['Class:N', 'Model:N', alt.Tooltip('Probability:Q', format='.4%')],
            ).properties(title='Class probabilities by model', height=350)
            st.altair_chart(chart, use_container_width=True)
            for result in results:
                with st.expander(MODEL_NAMES[result['model']]):
                    show_prediction(result)
        else:
            show_prediction(results[0])
        if any(r['label'] != 'ham' for r in results):
            st.info('Avoid clicking suspicious links. Verify the sender through an official channel.')
        st.caption('Scores are uncalibrated model outputs, not verified probabilities of fraud. '
                   'A ham prediction does not guarantee safety. Long messages may be truncated.')
