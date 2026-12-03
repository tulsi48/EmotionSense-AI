
import os
import json
import copy
import time
import pandas as pd
import streamlit as st
import plotly.express as px

from collections import Counter
from predict import RealTimeEmotionRecognizer


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EmotionSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. DIRECTORY CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

METRICS_PATH = os.path.join(
    RESULTS_DIR,
    "evaluation_metrics.json"
)


# ==================================================
# 3. EMOTION CONFIGURATION
# ==================================================

EMOTION_EMOJIS = {
    "anger": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😊",
    "neutral": "😐",
    "sadness": "😢",
    "surprise": "😲"
}

EMOTION_COLORS = {
    "anger": "#EF4444",
    "disgust": "#84CC16",
    "fear": "#8B5CF6",
    "joy": "#FBBF24",
    "neutral": "#94A3B8",
    "sadness": "#3B82F6",
    "surprise": "#F97316"
}


# ==================================================
# 4. CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(
            90deg, #818CF8, #C084FC
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(148,163,184,0.2);
        border-radius: 14px;
        padding: 16px;
    }

    div[data-testid="stChatMessage"] {
        border: 1px solid rgba(148,163,184,0.15);
        border-radius: 14px;
        padding: 12px;
        margin-bottom: 10px;
    }

    .stButton > button {
        border-radius: 10px;
        width: 100%;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 5. LOAD SHARED MODEL RESOURCES
# ==================================================

@st.cache_resource(show_spinner=False)
def load_recognizer():

    return RealTimeEmotionRecognizer()


# ==================================================
# 6. LOAD EVALUATION METRICS
# ==================================================

@st.cache_data
def load_metrics():

    if os.path.exists(METRICS_PATH):

        with open(
            METRICS_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    return None


# ==================================================
# 7. INITIALIZE SESSION STATE
# ==================================================

if "recognizer" not in st.session_state:

    with st.spinner(
        "Loading BERT and trained GRU model..."
    ):

        try:

            shared_recognizer = load_recognizer()

            # Share model weights, but keep conversation
            # memory separate for every user session.
            recognizer = copy.copy(
                shared_recognizer
            )

            recognizer.hidden_state = None

            recognizer.conversation_history = []

            st.session_state.recognizer = (
                recognizer
            )

        except Exception as e:

            st.error(
                f"Model loading failed: {e}"
            )

            st.stop()


if "messages" not in st.session_state:

    st.session_state.messages = []


if "latest_result" not in st.session_state:

    st.session_state.latest_result = None


recognizer = st.session_state.recognizer

evaluation = load_metrics()


# ==================================================
# 8. RESET CONVERSATION
# ==================================================

def reset_conversation():

    recognizer.reset_conversation()

    st.session_state.messages = []

    st.session_state.latest_result = None


# ==================================================
# 9. EMOTION PROBABILITY CHART
# ==================================================

def probability_chart(probabilities):

    df = pd.DataFrame({

        "Emotion": list(
            probabilities.keys()
        ),

        "Probability": list(
            probabilities.values()
        )
    })

    df["Probability"] *= 100

    df = df.sort_values(
        "Probability",
        ascending=True
    )

    fig = px.bar(
        df,
        x="Probability",
        y="Emotion",
        orientation="h",
        color="Emotion",
        color_discrete_map=EMOTION_COLORS,
        text_auto=".1f"
    )

    fig.update_layout(
        height=350,
        showlegend=False,
        xaxis_title="Softmax score (%)",
        yaxis_title=None,
        margin=dict(
            l=10,
            r=10,
            t=15,
            b=10
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    fig.update_xaxes(
        range=[0, 100]
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    return fig


# ==================================================
# 10. CONVERSATION DISTRIBUTION CHART
# ==================================================

def emotion_distribution_chart(messages):

    counts = Counter(

        message["predicted_emotion"]

        for message in messages
    )

    df = pd.DataFrame({

        "Emotion": list(counts.keys()),

        "Count": list(counts.values())
    })

    fig = px.pie(
        df,
        names="Emotion",
        values="Count",
        color="Emotion",
        color_discrete_map=EMOTION_COLORS,
        hole=0.55
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig.update_layout(
        height=350,
        margin=dict(
            l=10,
            r=10,
            t=20,
            b=10
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True
    )

    return fig


# ==================================================
# 11. EMOTION TIMELINE
# ==================================================

def emotion_timeline(messages):

    df = pd.DataFrame([

        {
            "Utterance": idx + 1,

            "Speaker": message["speaker"],

            "Emotion":
                message["predicted_emotion"],

            "Score":
                message["confidence"] * 100,

            "Text": message["text"]
        }

        for idx, message
        in enumerate(messages)
    ])

    fig = px.scatter(
        df,
        x="Utterance",
        y="Emotion",
        color="Emotion",
        size="Score",
        hover_data=[
            "Speaker",
            "Text",
            "Score"
        ],
        color_discrete_map=EMOTION_COLORS,
        size_max=25
    )

    fig.update_layout(
        height=350,
        showlegend=False,
        xaxis_title="Utterance number",
        yaxis_title="Predicted emotion",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    fig.update_xaxes(dtick=1)

    return fig


# ==================================================
# 12. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🧠 EmotionSense AI")

    st.caption(
        "Conversational Emotion Recognition"
    )

    st.divider()

    st.success("Model loaded successfully")

    st.subheader("Speaker Settings")

    known_speakers = sorted([

        name

        for name, idx
        in recognizer.speaker2id.items()

        if idx >= 2
    ])

    speaker_mode = st.radio(
        "Speaker type",
        [
            "Known speaker",
            "Custom speaker"
        ]
    )

    if speaker_mode == "Known speaker":

        default_index = (

            known_speakers.index("Ross")

            if "Ross" in known_speakers

            else 0
        )

        selected_speaker = st.selectbox(
            "Select speaker",
            known_speakers,
            index=default_index
        )

    else:

        selected_speaker = st.text_input(
            "Enter speaker name",
            value="Speaker A"
        )

        st.caption(
            "New speakers share the model's "
            "unknown-speaker embedding."
        )

    st.divider()

    st.subheader("Conversation Controls")

    st.metric(
        "Total utterances",
        len(st.session_state.messages)
    )

    st.button(
        "🔄 Reset Conversation",
        on_click=reset_conversation,
        use_container_width=True
    )

    if st.session_state.messages:

        export_data = json.dumps(
            st.session_state.messages,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            label="📥 Download Conversation",
            data=export_data,
            file_name="conversation.json",
            mime="application/json",
            use_container_width=True
        )

        export_df = pd.DataFrame(
            st.session_state.messages
        )

        st.download_button(
            label="📊 Download CSV",
            data=export_df.to_csv(index=False),
            file_name="conversation.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.divider()

    st.subheader("Model Information")

    st.markdown(
        """
        **Encoder:** BERT Base Uncased

        **Text features:** 768

        **Speaker embedding:** 32

        **GRU hidden size:** 128

        **Emotion classes:** 7

        **Trainable parameters:** 366,407

        **Dataset:** MELD
        """
    )

    st.caption(
        f"Running on: {recognizer.device}"
    )


# ==================================================
# 13. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">EmotionSense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Real-time speaker-aware conversational
    emotion recognition using BERT and GRU
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 14. DISPLAY MODEL PERFORMANCE
# ==================================================

if evaluation:

    test_metrics = evaluation["test_metrics"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{test_metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Weighted F1",
        f"{test_metrics['weighted_f1'] * 100:.2f}%"
    )

    col3.metric(
        "Macro F1",
        f"{test_metrics['macro_f1'] * 100:.2f}%"
    )

    col4.metric(
        "Best Epoch",
        evaluation["best_epoch"]
    )

else:

    st.info(
        "Evaluation metrics file not available."
    )

st.divider()


# ==================================================
# 15. APPLICATION TABS
# ==================================================

chat_tab, analytics_tab, evaluation_tab, about_tab = (
    st.tabs([
        "💬 Live Conversation",
        "📊 Conversation Analytics",
        "📈 Model Evaluation",
        "ℹ️ About"
    ])
)


# ==================================================
# 16. LIVE CONVERSATION TAB
# ==================================================

with chat_tab:

    chat_col, analysis_col = st.columns(
        [1.5, 1],
        gap="large"
    )

    with chat_col:

        st.subheader("Conversation")

        st.caption(
            f"Current speaker: {selected_speaker}"
        )

        # Display previous messages
        for message in st.session_state.messages:

            emotion = message[
                "predicted_emotion"
            ]

            emoji = EMOTION_EMOJIS.get(
                emotion,
                "😐"
            )

            with st.chat_message(
                "user",
                avatar=emoji
            ):

                st.markdown(
                    f"**{message['speaker']}**"
                )

                st.write(
                    message["text"]
                )

                st.caption(
                    f"{emoji} "
                    f"{emotion.capitalize()} | "
                    f"Score: "
                    f"{message['confidence'] * 100:.2f}%"
                )

        if not st.session_state.messages:

            st.info(
                "Select a speaker from the sidebar "
                "and enter an utterance to begin."
            )

        # User input
        prompt = st.chat_input(
            "Enter an utterance..."
        )

        if prompt:

            if not selected_speaker.strip():

                st.warning(
                    "Please enter a speaker name."
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing emotion..."
                    ):

                        start_time = (
                            time.perf_counter()
                        )

                        result = recognizer.predict(
                            speaker=selected_speaker,
                            text=prompt
                        )

                        inference_time = (
                            time.perf_counter()
                            - start_time
                        )

                        result["inference_time"] = (
                            inference_time
                        )

                    st.session_state.messages.append(
                        result
                    )

                    st.session_state.latest_result = (
                        result
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Prediction failed: {e}"
                    )

    # ==============================================
    # LATEST PREDICTION PANEL
    # ==============================================

    with analysis_col:

        st.subheader("Emotion Analysis")

        latest = st.session_state.latest_result

        if latest:

            emotion = latest[
                "predicted_emotion"
            ]

            emoji = EMOTION_EMOJIS.get(
                emotion,
                "😐"
            )

            st.markdown(
                f"## {emoji} {emotion.capitalize()}"
            )

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Softmax Score",
                f"{latest['confidence'] * 100:.2f}%"
            )

            metric2.metric(
                "Inference Time",
                f"{latest['inference_time'] * 1000:.0f} ms"
            )

            st.progress(
                float(latest["confidence"])
            )

            st.plotly_chart(
                probability_chart(
                    latest["probabilities"]
                ),
                use_container_width=True,
                key="latest_probabilities"
            )

            st.caption(
                "Softmax scores are not calibrated "
                "probabilities of correctness."
            )

            if not latest["known_speaker"]:

                st.warning(
                    "Unknown speaker detected. "
                    "Prediction reliability may be lower."
                )

            with st.expander(
                "Prediction details"
            ):

                st.json(latest)

        else:

            st.info(
                "Emotion probabilities will "
                "appear after your first message."
            )


# ==================================================
# 17. CONVERSATION ANALYTICS TAB
# ==================================================

with analytics_tab:

    st.subheader("Conversation Insights")

    messages = st.session_state.messages

    if messages:

        counts = Counter(

            message["predicted_emotion"]

            for message in messages
        )

        dominant_emotion = (
            counts.most_common(1)[0][0]
        )

        average_confidence = (

            sum(
                message["confidence"]

                for message in messages
            )

            / len(messages)
        )

        total_speakers = len({

            message["speaker"]

            for message in messages
        })

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Utterances",
            len(messages)
        )

        c2.metric(
            "Speakers",
            total_speakers
        )

        c3.metric(
            "Dominant Emotion",
            dominant_emotion.capitalize()
        )

        c4.metric(
            "Average Score",
            f"{average_confidence * 100:.2f}%"
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Emotion Distribution"
            )

            st.plotly_chart(
                emotion_distribution_chart(
                    messages
                ),
                use_container_width=True,
                key="emotion_distribution"
            )

        with col2:

            st.subheader(
                "Emotion Timeline"
            )

            st.plotly_chart(
                emotion_timeline(messages),
                use_container_width=True,
                key="emotion_timeline"
            )

        st.subheader(
            "Speaker-wise Emotion Analysis"
        )

        speaker_df = pd.DataFrame([

            {
                "Speaker": message["speaker"],

                "Emotion":
                    message["predicted_emotion"]
            }

            for message in messages
        ])

        speaker_counts = (

            speaker_df.groupby(
                ["Speaker", "Emotion"]
            )

            .size()

            .reset_index(name="Count")
        )

        speaker_fig = px.bar(
            speaker_counts,
            x="Speaker",
            y="Count",
            color="Emotion",
            barmode="group",
            color_discrete_map=EMOTION_COLORS
        )

        st.plotly_chart(
            speaker_fig,
            use_container_width=True,
            key="speaker_analysis"
        )

        st.subheader("Conversation History")

        history_df = pd.DataFrame([

            {
                "ID": idx + 1,

                "Speaker": message["speaker"],

                "Utterance": message["text"],

                "Emotion":
                    message["predicted_emotion"],

                "Score (%)": round(
                    message["confidence"] * 100,
                    2
                )
            }

            for idx, message
            in enumerate(messages)
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Start a conversation to view analytics."
        )


# ==================================================
# 18. MODEL EVALUATION TAB
# ==================================================

with evaluation_tab:

    st.subheader("Model Performance on MELD")

    if evaluation:

        metrics = evaluation["test_metrics"]

        baseline = evaluation["baseline_metrics"]

        comparison_df = pd.DataFrame({

            "Metric": [
                "Accuracy",
                "Macro F1",
                "Weighted F1"
            ],

            "Majority Baseline": [

                baseline["accuracy"],

                baseline["macro_f1"],

                baseline["weighted_f1"]
            ],

            "Speaker-Aware GRU": [

                metrics["accuracy"],

                metrics["macro_f1"],

                metrics["weighted_f1"]
            ]
        })

        comparison_long = comparison_df.melt(
            id_vars="Metric",
            var_name="Model",
            value_name="Score"
        )

        comparison_long["Score"] *= 100

        comparison_fig = px.bar(
            comparison_long,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".2f",
            color_discrete_sequence=[
                "#94A3B8",
                "#818CF8"
            ]
        )

        comparison_fig.update_layout(
            yaxis_title="Score (%)",
            yaxis_range=[0, 100],
            height=400
        )

        st.plotly_chart(
            comparison_fig,
            use_container_width=True,
            key="baseline_comparison"
        )

        st.metric(
            "Weighted F1 Improvement",
            (
                f"{evaluation['weighted_f1_improvement'] * 100:.2f}"
                " percentage points"
            )
        )

    st.divider()

    # Display saved evaluation graphs
    graph_files = [

        (
            "Confusion Matrix",
            "confusion_matrix.png"
        ),

        (
            "Normalized Confusion Matrix",
            "normalized_confusion_matrix.png"
        ),

        (
            "Class-wise Performance",
            "class_performance.png"
        ),

        (
            "Training and Validation Loss",
            "loss_curve.png"
        ),

        (
            "Weighted F1 Learning Curve",
            "weighted_f1_curve.png"
        ),

        (
            "Macro F1 Learning Curve",
            "macro_f1_curve.png"
        )
    ]

    for i in range(0, len(graph_files), 2):

        columns = st.columns(2)

        for j, column in enumerate(columns):

            if i + j < len(graph_files):

                title, filename = graph_files[i + j]

                image_path = os.path.join(
                    RESULTS_DIR,
                    filename
                )

                with column:

                    st.markdown(f"#### {title}")

                    if os.path.exists(image_path):

                        st.image(
                            image_path,
                            use_container_width=True
                        )

                    else:

                        st.caption(
                            "Graph not available."
                        )

    report_path = os.path.join(
        RESULTS_DIR,
        "classification_report.csv"
    )

    if os.path.exists(report_path):

        st.subheader("Classification Report")

        report_df = pd.read_csv(report_path)

        st.dataframe(
            report_df,
            use_container_width=True
        )


# ==================================================
# 19. ABOUT TAB
# ==================================================

with about_tab:

    st.subheader("About EmotionSense AI")

    st.markdown(
        """
        EmotionSense AI is a text-based conversational
        emotion recognition research prototype.

        Unlike context-free sentiment classifiers,
        this system incorporates previous utterances
        and speaker identity when predicting emotions.

        ### Model Architecture

        BERT Encoder (768 dimensions)

        + Speaker Embedding (32 dimensions)

        → Feature Fusion (800 dimensions)

        → GRU (128 hidden dimensions)

        → Dropout (0.3)

        → Linear Classifier (7 emotion classes)

        ### Dataset

        MELD: Multimodal EmotionLines Dataset

        - Training utterances: 9,989
        - Validation utterances: 1,109
        - Testing utterances: 2,610
        - Total conversations: 1,432

        ### Technologies

        Python, PyTorch, Hugging Face Transformers,
        Streamlit, Plotly, NumPy, Pandas and Scikit-learn.

        ### Limitations

        - Limited performance on fear and disgust.
        - Unseen speakers share an unknown embedding.
        - Predictions are not calibrated confidence estimates.
        - Only textual information is considered.
        - Not suitable for psychological diagnosis.
        - Speaker-awareness benefits require ablation testing.
        """
    )


# ==================================================
# 20. FOOTER
# ==================================================

st.divider()

st.caption(
    "EmotionSense AI | BERT + Speaker-Aware GRU | "
    "Research Prototype"
)
