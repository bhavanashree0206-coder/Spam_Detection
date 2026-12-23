"""
app.py
------
Clean, modern Streamlit web application for the SMS Spam Message Detection system.

Run the app with:
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

from predict import artifacts_exist, load_artifacts, predict_message
from train_model import train_and_save_model

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling (works cleanly in both Light and Dark Streamlit themes)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 820px;
        }
        .app-header {
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: linear-gradient(
                135deg,
                rgba(59, 130, 246, 0.08),
                rgba(16, 185, 129, 0.06)
            );
            margin-bottom: 1.25rem;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .app-subtitle {
            font-size: 1rem;
            opacity: 0.85;
            margin: 0;
            line-height: 1.5;
        }
        .result-card-spam {
            padding: 1.3rem 1.5rem;
            border-radius: 12px;
            border: 1.5px solid #dc2626;
            border-left: 7px solid #dc2626;
            background-color: rgba(220, 38, 38, 0.10);
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .result-card-ham {
            padding: 1.3rem 1.5rem;
            border-radius: 12px;
            border: 1.5px solid #16a34a;
            border-left: 7px solid #16a34a;
            background-color: rgba(22, 163, 74, 0.10);
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .result-title-spam {
            color: #dc2626;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .result-title-ham {
            color: #16a34a;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .result-desc {
            font-size: 0.98rem;
            margin: 0;
            opacity: 0.92;
        }
        .metric-card {
            padding: 0.85rem 1rem;
            border-radius: 10px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background-color: rgba(128, 128, 128, 0.05);
            text-align: center;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0;
        }
        .footer-note {
            font-size: 0.82rem;
            opacity: 0.68;
            text-align: center;
            margin-top: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load Trained Model (cached so predictions are instant)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_bundle():
    """Load the saved model, vectorizer, and metrics once per session."""
    return load_artifacts()


# Example messages for quick testing
SPAM_EXAMPLE = (
    "CONGRATULATIONS! You've won a FREE £1,000 cash prize! "
    "Call 09061701461 NOW to claim your reward or visit http://win-prize.example"
)
HAM_EXAMPLE = (
    "Hey, are we still meeting at the library at 4 pm to finish our project? "
    "Let me know if you need me to bring anything."
)


def set_message(text: str) -> None:
    """Callback to fill the message input box when an example button is clicked."""
    st.session_state["message_input"] = text
    st.session_state["last_result"] = None


def clear_message() -> None:
    """Callback to clear the input box and hide the previous prediction."""
    st.session_state["message_input"] = ""
    st.session_state["last_result"] = None


def render_sidebar(metrics: dict | None) -> None:
    """Display project information, ML workflow steps, and dataset summary."""
    with st.sidebar:
        st.header("About This Project")
        st.write(
            "This beginner-friendly web app detects whether an SMS or text "
            "message is **Spam** or **Not Spam (Ham)** using classic Machine "
            "Learning trained from scratch — **no pretrained AI model** is used."
        )

        st.divider()
        st.subheader("How It Works")
        st.markdown(
            """
            1. **Dataset** — Learns from labeled SMS messages (`ham` / `spam`).
            2. **NLP Preprocessing** — Lowercases text, marks links/money/numbers,
               removes punctuation & filler stopwords.
            3. **TF-IDF Vectorizer** — Turns cleaned words & phrases into numbers.
            4. **Multinomial Naive Bayes** — Calculates spam vs. ham probabilities.
            5. **Prediction** — Displays the result clearly with confidence scores.
            """
        )

        if metrics:
            st.divider()
            st.subheader("Dataset & Model")
            ds = metrics["dataset"]
            mi = metrics["model_info"]
            st.markdown(
                f"""
                - **Dataset:** {ds['name']}
                - **Unique messages:** {ds['total_unique']:,}
                  ({ds['ham_count']:,} ham, {ds['spam_count']:,} spam)
                - **Train / Test split:** {ds['train_size']:,} / {ds['test_size']:,}
                - **Vocabulary size:** {ds['vocabulary_size']:,} terms
                - **Algorithm:** {mi['algorithm']} (`alpha={mi['alpha']}`)
                """
            )

        st.divider()
        st.subheader("Tech Stack")
        st.markdown(
            "Python • Pandas • NumPy • Scikit-learn • TF-IDF • "
            "Multinomial Naive Bayes • Streamlit"
        )


def render_metrics_row(metrics: dict) -> None:
    """Render four clean metric cards highlighting model performance."""
    accuracy_pct = metrics["accuracy"] * 100
    precision_pct = metrics["precision"] * 100
    recall_pct = metrics["recall"] * 100
    total_unique = metrics["dataset"]["total_unique"]

    cols = st.columns(4)
    items = [
        ("Model Accuracy", f"{accuracy_pct:.2f}%"),
        ("Spam Precision", f"{precision_pct:.2f}%"),
        ("Spam Recall", f"{recall_pct:.2f}%"),
        ("Messages Used", f"{total_unique:,}"),
    ]
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_prediction(result: dict) -> None:
    """Display the Spam (red) or Not Spam (green) prediction card and details."""
    is_spam = result["is_spam"]
    spam_prob = result["spam_probability"]
    ham_prob = result["ham_probability"]
    confidence = result["confidence"]

    if is_spam:
        st.markdown(
            f"""
            <div class="result-card-spam">
                <div class="result-title-spam">🚨 SPAM Detected</div>
                <p class="result-desc">
                    This message looks like <strong>Spam</strong>
                    with <strong>{confidence:.1f}%</strong> confidence.
                    Be cautious with unknown links, urgent requests, or prize claims.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card-ham">
                <div class="result-title-ham">✅ Not Spam (Ham)</div>
                <p class="result-desc">
                    This message looks like a <strong>normal (Not Spam)</strong> message
                    with <strong>{confidence:.1f}%</strong> confidence.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Probability breakdown bars
    prob_col1, prob_col2 = st.columns(2)
    with prob_col1:
        st.markdown(f"**Spam Probability:** `{spam_prob:.2f}%`")
        st.progress(min(max(spam_prob / 100.0, 0.0), 1.0))
    with prob_col2:
        st.markdown(f"**Not Spam (Ham) Probability:** `{ham_prob:.2f}%`")
        st.progress(min(max(ham_prob / 100.0, 0.0), 1.0))

    # Educational NLP preprocessing walkthrough
    steps = result["preprocessing_steps"]
    with st.expander("See how the message was processed (NLP steps)"):
        st.markdown("**1. Original message:**")
        st.code(steps["original"], language="text")

        st.markdown("**2. Lowercase + normalized markers (links, money, numbers):**")
        st.code(steps["normalized"], language="text")

        st.markdown("**3. Final cleaned text sent to TF-IDF:**")
        if steps["cleaned"]:
            st.code(steps["cleaned"], language="text")
            st.caption(
                f"Kept {len(steps['tokens'])} meaningful word(s): "
                + ", ".join(f"`{t}`" for t in steps["tokens"])
            )
        else:
            st.info(
                "No meaningful words remained after removing punctuation and stopwords."
            )


def render_model_details(metrics: dict) -> None:
    """Expandable section displaying confusion matrix and top learned terms."""
    with st.expander("View Model Performance & Top Learned Words"):
        cm = metrics["confusion_matrix"]
        st.markdown("**Confusion Matrix (Unseen Test Set)**")
        cm_df = pd.DataFrame(
            [
                [cm[0][0], cm[0][1]],
                [cm[1][0], cm[1][1]],
            ],
            index=["Actually Not Spam (Ham)", "Actually Spam"],
            columns=["Predicted Not Spam", "Predicted Spam"],
        )
        st.dataframe(cm_df, width="stretch")
        st.caption(
            f"F1-Score: **{metrics['f1_score'] * 100:.2f}%** • "
            f"Correctly classified **{cm[0][0] + cm[1][1]:,}** out of "
            f"**{cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]:,}** test messages."
        )

        st.markdown("**Words Strongly Associated With Each Class**")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("Top **Spam** indicators")
            spam_df = pd.DataFrame(
                metrics["top_spam_features"], columns=["Term", "Strength"]
            )
            st.dataframe(spam_df, hide_index=True, width="stretch")
        with col2:
            st.markdown("Top **Not Spam (Ham)** indicators")
            ham_df = pd.DataFrame(
                metrics["top_ham_features"], columns=["Term", "Strength"]
            )
            st.dataframe(ham_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
def main() -> None:
    # Ensure session state keys exist
    if "message_input" not in st.session_state:
        st.session_state["message_input"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    # Header banner
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">🛡️ SMS Spam Message Detector</h1>
            <p class="app-subtitle">
                Enter or paste any text message below to check whether it is
                <strong>Spam</strong> or <strong>Not Spam (Ham)</strong>.
                Powered by <strong>NLP</strong>, <strong>TF-IDF Vectorization</strong>,
                and a <strong>Multinomial Naive Bayes</strong> model trained from scratch
                on the SMS Spam Collection Dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check if the model has been trained yet
    if not artifacts_exist():
        render_sidebar(None)
        st.warning(
            "No trained model found yet! Click the button below to train the "
            "model now, or run `python train_model.py` in your terminal."
        )
        if st.button("Train Model Now", type="primary"):
            with st.spinner("Training Multinomial Naive Bayes model..."):
                try:
                    train_and_save_model()
                    st.cache_resource.clear()
                    st.success("Model trained and saved successfully!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
        return

    model, vectorizer, metrics = get_model_bundle()
    render_sidebar(metrics)
    render_metrics_row(metrics)

    st.markdown("### Check a Message")

    # Quick example buttons
    ex_col1, ex_col2, ex_spacer = st.columns([1.3, 1.3, 2])
    with ex_col1:
        st.button(
            "Try Spam Example",
            on_click=set_message,
            args=(SPAM_EXAMPLE,),
            width="stretch",
        )
    with ex_col2:
        st.button(
            "Try Not Spam Example",
            on_click=set_message,
            args=(HAM_EXAMPLE,),
            width="stretch",
        )

    # Message input text area
    user_message = st.text_area(
        label="Enter or paste your message:",
        key="message_input",
        height=130,
        placeholder="Example: Congratulations! You won a free voucher. Call now to claim...",
    )

    # Action buttons
    btn_col1, btn_col2, btn_spacer = st.columns([1.2, 0.9, 2.9])
    with btn_col1:
        predict_clicked = st.button("Predict", type="primary", width="stretch")
    with btn_col2:
        st.button("Clear", on_click=clear_message, width="stretch")

    # Run prediction when Predict is clicked
    if predict_clicked:
        if not user_message.strip():
            st.session_state["last_result"] = None
            st.warning("Please enter or paste a message before clicking **Predict**.")
        else:
            st.session_state["last_result"] = predict_message(
                user_message, model, vectorizer
            )

    # Display latest prediction result
    if st.session_state["last_result"] is not None:
        render_prediction(st.session_state["last_result"])

    st.divider()
    render_model_details(metrics)

    st.markdown(
        """
        <div class="footer-note">
            Built with Python, Pandas, NumPy, Scikit-learn &amp; Streamlit •
            Trained from scratch on the UCI SMS Spam Collection Dataset (no pretrained AI model)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
