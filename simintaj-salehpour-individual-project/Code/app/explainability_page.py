"""FinBuddy: SMS and email explainability."""

import importlib
import sys
from pathlib import Path
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


CODE_DIR = Path(__file__).resolve().parents[1]

SEED = 42
NUM_SAMPLES = 2000
NUM_FEATURES = 10
MAX_EVALS = 2000


@st.cache_resource
def load_api(message_type):
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))

    folder = "Message" if message_type == "SMS" else "Emails"

    return importlib.import_module(
        f"src.models.{folder}.predict"
    )


def show_chart(features, title, axis_title):
    frame = pd.DataFrame(
        features, columns=["Feature", "Weight"]
    )

    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("Weight:Q", title=axis_title),
            y=alt.Y("Feature:N", sort="-x"),
            color=alt.condition(
                alt.datum.Weight >= 0,
                alt.value("#16856b"),
                alt.value("#c45536"),
            ),
            tooltip=["Feature", "Weight"],
        )
        .properties(title=title, height=350)
    )

    st.altair_chart(chart, use_container_width=True)


def explain_lime(text, proba, labels, target):
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(
        class_names=list(labels),
        random_state=SEED,
    )

    start = perf_counter()

    explanation = explainer.explain_instance(
        text,
        proba,
        labels=(target,),
        num_features=NUM_FEATURES,
        num_samples=NUM_SAMPLES,
    )

    return {
        "features": explanation.as_list(label=target),
        "r2": float(explanation.score),
        "seconds": perf_counter() - start,
    }


def explain_shap(text, proba, labels, target, tokenizer):
    import shap

    masker = shap.maskers.Text(
        tokenizer,
        mask_token=tokenizer.mask_token,
    )

    explainer = shap.Explainer(
        proba,
        masker,
        algorithm="partition",
        output_names=list(labels),
        seed=SEED,
    )

    start = perf_counter()

    explanation = explainer(
        [text],
        max_evals=MAX_EVALS,
        batch_size=32,
        silent=True,
    )[0]

    weights = np.asarray(explanation.values)[:, target]
    tokens = list(explanation.data)

    indices = sorted(
        range(len(weights)),
        key=lambda i: abs(weights[i]),
        reverse=True,
    )[:NUM_FEATURES]

    features = [
        (
            f"{str(tokens[i]).strip() or '[empty]'} ({i})",
            float(weights[i]),
        )
        for i in indices
    ]

    base = float(explanation.base_values[target])
    probability = float(proba([text])[0, target])

    return {
        "features": features,
        "base_value": base,
        "residual": probability - base - float(weights.sum()),
        "seconds": perf_counter() - start,
    }


def live_explanation():

    message_type = st.radio(
        "Message type",
        ["SMS", "Email"],
        horizontal=True,
    )

    model = "bert"

    st.caption(
        "Model: BERT" if message_type == "SMS"
        else "Model: DistilBERT"
    )

    subject = ""

    if message_type == "Email":
        subject = st.text_input(
            "Email subject (optional)",
            max_chars=300,
        )

    text = st.text_area(
        "Enter your message",
        height=180,
        max_chars=20000,
    )

    method = st.radio(
        "Explanation method",
        ["LIME", "SHAP", "Both"],
        horizontal=True,
    )

    st.caption(
        "Green features support the predicted class. "
        "Red features oppose it."
    )

    if not st.button(
        "Generate Explanation",
        type="primary",
        use_container_width=True,
    ):
        return

    if not (text.strip() or subject.strip()):
        st.warning("Please enter a message.")
        return

    try:
        api = load_api(message_type)
        labels = list(api.LABELS)

        if message_type == "Email":
            prepared = api.prepare(text, subject)

            def proba(texts):
                return api.predict_proba(
                    list(texts), model, clean=False
                )

        else:
            prepared = text

            def proba(texts):
                return api.predict_proba(
                    list(texts), model
                )

        _, _, extra = api.load_model(model)
        tokenizer = extra[0]

        token_count = len(
            tokenizer(
                prepared,
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]
        )

        if message_type == "SMS":
            max_tokens = 126
        else:
            max_tokens = extra[2].get("max_len", 256) - 2

        if token_count > max_tokens:
            st.warning(
                f"Please shorten the message to "
                f"{max_tokens} tokens or fewer "
                "for a complete explanation."
            )
            return

        scores = proba([prepared])[0]
        target = int(scores.argmax())
        label = labels[target]

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric("Prediction", label.upper())
        col2.metric("Model confidence", f"{scores[target]:.2%}")

        st.caption(
            "Model confidence is not a calibrated "
            "probability of real-world fraud."
        )

        probabilities = pd.DataFrame({
            "Class": labels,
            "Probability": scores,
        })

        st.bar_chart(
            probabilities.set_index("Class")
        )

        methods = (
            ["LIME", "SHAP"]
            if method == "Both"
            else [method]
        )

        columns = st.columns(len(methods))

        for column, selected in zip(columns, methods):
            with column:
                st.subheader(selected)

                try:
                    with st.spinner(
                        f"Generating {selected} explanation..."
                    ):
                        if selected == "LIME":
                            result = explain_lime(
                                prepared,
                                proba,
                                labels,
                                target,
                            )

                            show_chart(
                                result["features"],
                                "Important words",
                                "Local LIME weight",
                            )

                            st.metric(
                                "Local R²",
                                f"{result['r2']:.3f}",
                            )

                        else:
                            result = explain_shap(
                                prepared,
                                proba,
                                labels,
                                target,
                                tokenizer,
                            )

                            show_chart(
                                result["features"],
                                "Important tokens",
                                "SHAP contribution",
                            )

                            st.metric(
                                "Additivity residual",
                                f"{result['residual']:.6f}",
                            )

                        st.caption(
                            f"Execution time: "
                            f"{result['seconds']:.2f} seconds"
                        )

                except Exception as error:
                    st.error(f"{selected} failed: {error}")

        st.info(
            "These explanations describe model behavior. "
            "They do not independently establish whether "
            "a message is fraudulent."
        )

    except Exception as error:
        st.error(f"Unable to explain the message: {error}")


def experimental_results():

    message_type = st.radio(
        "Research dataset",
        ["SMS", "Email"],
        horizontal=True,
        key="research_type",
    )

    folder = "message" if message_type == "SMS" else "email"

    root = CODE_DIR / "results" / folder

    metrics = (
        root / "metrics" / "explainability" / "comparison"
    )

    figures = (
        root / "figures" / "explainability" / "comparison"
    )

    st.subheader("LIME vs. SHAP")

    summary_path = metrics / "comparison_summary.csv"

    if summary_path.exists():
        st.dataframe(
            pd.read_csv(summary_path, index_col=0).round(4),
            use_container_width=True,
        )
    else:
        st.info("Comparison summary is not available.")

    for filename, title in [
        ("feature_agreement.png", "Feature agreement"),
        ("execution_time.png", "Execution time"),
        ("class_top_words.png", "Class-level SHAP results"),
    ]:
        path = figures / filename

        if path.exists():
            st.subheader(title)
            st.image(str(path), use_container_width=True)

    comparison_path = metrics / "explanation_comparison.csv"

    if comparison_path.exists():
        results = pd.read_csv(comparison_path)

        if results.empty:
            st.info("No experimental samples are available.")
            return

        st.subheader("Individual test examples")

        sample_id = st.selectbox(
            "Select test sample",
            results["sample_id"].tolist(),
        )

        row = results[
            results["sample_id"] == sample_id
        ].iloc[0]

        col1, col2 = st.columns(2)

        col1.metric("True label", row["true_label"])
        col2.metric("Predicted label", row["predicted_label"])

        image_path = figures / f"sample_{sample_id}.png"

        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True,
            )

        st.dataframe(
            row.to_frame("Value"),
            use_container_width=True,
        )

        st.caption(
            "Results are based on selected test examples, "
            "not the entire dataset."
        )

    else:
        st.info("Saved experimental comparisons are unavailable.")


def render():

    st.title("🔍 Explainable AI")

    st.write(
        "Understand why FinBuddy classifies a message "
        "using LIME and SHAP."
    )

    live_tab, research_tab = st.tabs([
        "Live Explanation",
        "Experimental Results",
    ])

    with live_tab:
        live_explanation()

    with research_tab:
        experimental_results()