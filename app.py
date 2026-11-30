import streamlit as st
from collections import Counter
import uuid
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os
from openai import OpenAI
from anthropic import Anthropic
from google import genai
import json
import random

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Chat Cluster Simulator",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Chat Session Simulator")
st.caption("Simulate conversations and automatically classify sessions.")

# -----------------------------
# Cluster definitions
# -----------------------------

@st.cache_data
def load_data():
    centers = np.load("src/data/centers.npy")
    # load in parquet files and joing on cluster_id for top_models per cluster
    df_models = pd.read_parquet("src/CleanData_And_Results/clean_en.parquet")
    df_clusters = pd.read_parquet("src/data/clusters.parquet")
    return {"centers": centers, "LLMs": df_models, "clusters": df_clusters}


LABELS = {0: "AI and models", 1: "Calculations", 2: "Programming", 3: "Explanations",
        4: "Generating/Building", 5: "Troubleshooting", 6: "Creative writing",
        7: "Business and Education", 8: "Comparison and shopping"}
COLORS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'cyan', 'pink', 'black']

# Deprecated model names (from the data) -> models actually called today
MODEL_ALIASES = {
    "claude-opus-4-20250514": "claude-opus-4-8",
    "gemini-2.5-pro": "gemini-3.8-flash",
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
}


def resolve_model(model):
    return MODEL_ALIASES.get(model, model)


@st.cache_resource
def load_api_keys():
    # Based on the data, these were the winning models
    # gemini-2.5-pro
    # gemini-2.5-flash   
    # claude-opus-4-20250514   
    # o3-2025-04-16   
    load_dotenv()
    gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
    )
    claude_client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
    )
    openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
    )
    clients = {}
    clients["gemini-2.5-pro"] = gemini_client
    clients["gemini-2.5-flash"] = gemini_client
    clients["o3-2025-04-16"] = openai_client
    clients["claude-opus-4-20250514"] = claude_client
    return clients

def build_api_history(messages):
    history = []

    for msg in messages:

        if msg.get("role") == "user":
            history.append({
                "role": "user",
                "content": msg["content"]
            })

        elif "comparison_id" in msg:
            selected = msg.get("selected_model")

            if selected == msg["model_a"]:
                response = msg["response_a"]
            elif selected == msg["model_b"]:
                response = msg["response_b"]
            else:
                continue

            history.append({
                "role": "assistant",
                "content": response
            })

        elif msg.get("role") == "assistant" and "content" in msg:
            history.append({
                "role": "assistant",
                "content": msg["content"]
            })

    return history

def get_llm_responses(messages, cluster_id):
    all_responses = {}
    history = build_api_history(messages)
    for original_model in CLUSTERS[cluster_id]["top_models"]:
        client = CLIENTS.get(original_model)
        model = resolve_model(original_model)

        if client is None:
            all_responses[model] = (
                f"⚠️ No API client configured for {original_model}"
            )
            continue

        if model.startswith("gemini"):

            gemini_messages = [
            {
                "role": "user" if msg["role"] == "user" else "model",
                "parts": [{"text": msg["content"]}]
            }
            for msg in history]
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=gemini_messages
                )
                all_responses[model] = response.text
            except Exception as e:
                all_responses[model] = (
                    f"⚠️ Unable to generate response: {str(e)}"
                )

        elif model.startswith("claude"):
            try:
                response = client.messages.create(
                    model=model,
                    max_tokens=1024,
                    messages=history
                )
                all_responses[model] = response.content[0].text
            except Exception as e:
                all_responses[model] = (
                    f"⚠️ Unable to generate response: {str(e)}"
                )
        elif model.startswith("o3"):
            try:
                response = client.responses.create(
                    model=model,
                    input=history
                )
                all_responses[model] = response.output_text

            except Exception as e:
                all_responses[model] = (
                    f"⚠️ Unable to generate response: {str(e)}"
                )
    return all_responses

@st.cache_data
def setup_clusters():

    clusters = {}

    data_dict = load_data()
    # optimal k = 9 as found out in EDA by Kayla
    K_CHOSEN = data_dict["centers"].shape[0]


    # join data_dict["LLMs"] and data_dict["clusters"] on id and return top two LLMs
    merged = data_dict["LLMs"].merge(
    data_dict["clusters"],
    on="id",
    how="inner"
    )
    # Decisive votes only (matches the report): ties and both_bad are not wins
    merged = merged[merged["winner"].isin(["model_a", "model_b"])].copy()
    merged["winning_model"] = np.where(
    merged["winner"] == "model_a",
    merged["model_a"],
    merged["model_b"]
    )
    top_two = (
    merged.groupby(["cluster", "winning_model"])
    .size()
    .reset_index(name="wins")
    .sort_values("wins", ascending=False)
    .groupby("cluster")
    .head(2)
    .reset_index(drop=True)
    )

    for i in range(K_CHOSEN):
        sub = top_two[top_two["cluster"] == i]
        models = sub["winning_model"].tolist()
        prior_wins = {
            resolve_model(m): int(w)
            for m, w in zip(sub["winning_model"], sub["wins"])
        }
        clusters[i] = {
            "prior_wins": prior_wins,
            "number": i,
            "color": COLORS[i],
            "label": LABELS[i],
            "centroid": data_dict["centers"][i],
            "top_models": models
        }

    return clusters

CLIENTS = load_api_keys()
CLUSTERS = setup_clusters()


# -----------------------------
# Session initialization
# -----------------------------
if "sessions" not in st.session_state:
    first_id = str(uuid.uuid4())
    st.session_state.sessions = {
        first_id: {
            "name": "Session 1",
            "messages": []
        }
    }
    st.session_state.active_session = first_id
    st.session_state.session_counter = 1

if "feedback" not in st.session_state:
    st.session_state.feedback = []

# -----------------------------
# Classification
# -----------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


def classify_session(messages):
    """Classify a conversation using distance to the closest K-means centroid."""

    # Extract all user messages
    user_messages = [
        msg["content"].strip()
        for msg in messages
        if msg.get("role") == "user" and msg.get("content", "").strip()
    ]

    # No messages yet: default to cluster 0
    if not user_messages:
        return 0

    # Load embedding model
    model = load_embedding_model()

    # Embed each user message
    embeddings = model.encode(
        user_messages,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Average embeddings to represent the entire conversation
    conversation_embedding = np.mean(
        embeddings,
        axis=0
    )

    # Normalize the average embedding
    norm = np.linalg.norm(conversation_embedding)

    if norm > 0:
        conversation_embedding /= norm

    # Calculate Euclidean distance to each centroid
    scores = {}

    for cluster, info in CLUSTERS.items():
        centroid = np.asarray(
            info["centroid"],
            dtype="float32"
        )

        scores[cluster] = np.linalg.norm(
            conversation_embedding - centroid
        )

    # Return the closest centroid
    return min(scores, key=scores.get)


PRIOR_STRENGTH = 5  # historical data counts as this many "votes" in total


def predict_model(cluster_id, sessions):
    """Predict which of OUR current models the user will pick for this cluster.

    Historical win shares (from the old models) act as a prior worth
    PRIOR_STRENGTH votes; every real selection made in the app adds a vote
    for the model that was actually chosen. Ties fall back to history.
    """
    info = CLUSTERS[cluster_id]
    candidates = [resolve_model(m) for m in info["top_models"]]

    if not candidates:
        return None

    prior = info.get("prior_wins", {})
    total = sum(prior.get(m, 0) for m in candidates) or 1

    live = Counter()
    for session in sessions.values():
        for msg in session["messages"]:
            if (
                "comparison_id" in msg
                and msg.get("cluster_id") == cluster_id
                and msg.get("selected_model")
            ):
                live[msg["selected_model"]] += 1

    scores = {
        m: PRIOR_STRENGTH * prior.get(m, 0) / total + live[m]
        for m in candidates
    }
    return max(candidates, key=scores.get)  # first max wins ties


def calculate_model_metrics(sessions):

    comparisons = []

    for session in sessions.values():
        for msg in session["messages"]:

            if "comparison_id" not in msg:
                continue

            actual = msg.get("selected_model")

            if actual is None:
                continue

            # Support comparisons created before predicted_model was added
            predicted = msg.get("predicted_model")

            if predicted is None:
                cluster_id = msg["cluster_id"]
                models = CLUSTERS[cluster_id]["top_models"]
                predicted = resolve_model(models[0]) if models else None

            if predicted is not None:
                comparisons.append({
                    "predicted": predicted,
                    "actual": actual
                })

    if not comparisons:
        return None, None

    labels = sorted(set(
        [x["predicted"] for x in comparisons] +
        [x["actual"] for x in comparisons]
    ))

    correct = sum(
        x["predicted"] == x["actual"]
        for x in comparisons
    )

    accuracy = correct / len(comparisons)

    results = []

    for model in labels:

        tp = sum(
            x["predicted"] == model and x["actual"] == model
            for x in comparisons
        )

        fp = sum(
            x["predicted"] == model and x["actual"] != model
            for x in comparisons
        )

        fn = sum(
            x["predicted"] != model and x["actual"] == model
            for x in comparisons
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        results.append({
            "Model": model,
            "Precision": precision,
            "Recall": recall,
            "Correct": tp,
            "Predicted": tp + fp,
            "Selected": tp + fn
        })

    metrics = pd.DataFrame(results)

    macro_precision = metrics["Precision"].mean()
    macro_recall = metrics["Recall"].mean()

    summary = {
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "total": len(comparisons),
        "correct": correct
    }

    return summary, metrics

def export_sessions_to_csv(sessions):

    rows = []

    for session_id, session in sessions.items():

        messages = session["messages"]

        # Classify session
        cluster_id = classify_session(messages)

        # Calculate metrics for this individual session
        summary, model_metrics = calculate_model_metrics({
            session_id: session
        })

        # Count message types
        user_messages = sum(
            msg.get("role") == "user"
            for msg in messages
        )

        comparisons = [
            msg for msg in messages
            if "comparison_id" in msg
        ]

        # Handle sessions without completed comparisons
        if summary is not None:
            accuracy = summary["accuracy"]
            precision = summary["precision"]
            recall = summary["recall"]
            correct = summary["correct"]
            total = summary["total"]

            per_model_metrics = model_metrics.to_dict(
                orient="records"
            )
        else:
            accuracy = None
            precision = None
            recall = None
            correct = 0
            total = 0
            per_model_metrics = []

        # One row per session
        rows.append({

            "session_id": session_id,
            "session_name": session["name"],

            "cluster_id": cluster_id,
            "cluster_label": CLUSTERS[cluster_id]["label"],

            "message_count": len(messages),
            "user_message_count": user_messages,
            "comparison_count": len(comparisons),

            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,

            "correct_predictions": correct,
            "total_predictions": total,

            # Nested data stored as JSON strings
            "message_history": json.dumps(
                messages,
                ensure_ascii=False
            ),

            "per_model_metrics": json.dumps(
                per_model_metrics,
                ensure_ascii=False
            )
        })

    return pd.DataFrame(rows)

# -----------------------------
# Sidebar: session management
# -----------------------------
with st.sidebar:
    st.header("Chat Sessions")

    if st.button("➕ New Session", use_container_width=True):
        st.session_state.session_counter += 1
        new_id = str(uuid.uuid4())

        st.session_state.sessions[new_id] = {
            "name": f"Session {st.session_state.session_counter}",
            "messages": []
        }

        st.session_state.active_session = new_id
        st.rerun()

    session_ids = list(st.session_state.sessions.keys())

    selected_id = st.selectbox(
        "Select a session",
        session_ids,
        index=session_ids.index(st.session_state.active_session),
        format_func=lambda x: st.session_state.sessions[x]["name"]
    )

    st.session_state.active_session = selected_id

    st.divider()
    st.header("Cluster Legend")

    # Calculate cluster counts across sessions
    cluster_counts = Counter()

    for session in st.session_state.sessions.values():
        cluster = classify_session(session["messages"])
        cluster_counts[cluster] += 1

    for cluster, info in CLUSTERS.items():
        color = info["color"]
        count = cluster_counts[cluster]

        st.markdown(
            f"""
            <div style="display:flex; align-items:center;
                        margin-bottom:12px; gap:10px;">
                <div style="width:13px;height:13px;
                            border-radius:50%;
                            background-color:{color};">
                </div>
                <div style="flex:1;">{info["label"]}</div>
                <b>{count}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    st.caption(
        f"Total sessions: {len(st.session_state.sessions)}"
    )

    st.divider()

    st.subheader("Export Data")

    # Generate CSV
    export_df = export_sessions_to_csv(
        st.session_state.sessions
    )

    csv_data = export_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Session Data (CSV)",
        data=csv_data,
        file_name="chat_sessions_export.csv",
        mime="text/csv",
        use_container_width=True
    )

    
    st.divider()
    st.header("Model Evaluation")

    summary, model_metrics = calculate_model_metrics(
        st.session_state.sessions
    )

    if summary is None:
        st.caption("Select model responses to start evaluating predictions.")

    else:
        st.metric(
            "Prediction Accuracy",
            f"{summary['accuracy']:.1%}",
            help="Percentage of comparisons where the predicted best model matched the user's selection."
        )

        st.caption(
            f"{summary['correct']} correct predictions out of "
            f"{summary['total']} completed comparisons"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Macro Precision",
                f"{summary['precision']:.1%}"
            )

        with col2:
            st.metric(
                "Macro Recall",
                f"{summary['recall']:.1%}"
            )

        st.markdown("**Per-model performance**")

        display_metrics = model_metrics.copy()

        for col in ["Precision", "Recall"]:
            display_metrics[col] = display_metrics[col].map(
                lambda x: f"{x:.1%}"
            )

        st.dataframe(
            display_metrics,
            hide_index=True,
            use_container_width=True
        )


# -----------------------------
# Main chat interface
# -----------------------------
active = st.session_state.sessions[
    st.session_state.active_session
]

messages = active["messages"]
cluster = classify_session(messages)
color = COLORS[cluster]

# Cluster information
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader(active["name"])

with col2:
    st.markdown(
        f"""
        <div style="background-color:{color};
                    color:white;
                    padding:8px 14px;
                    border-radius:8px;
                    text-align:center;
                    font-weight:bold;">
            {CLUSTERS[cluster]["label"]}
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption("Current session classification")

st.divider()


# -----------------------------
# Display chat history
# -----------------------------
for message in messages:

    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])

    elif "comparison_id" in message:

        col_a, col_b = st.columns(2)

        with col_a:
            with st.container(border=True):
                st.markdown(f"**{message['model_a']}**")
                st.markdown(message["response_a"])

                if st.button(
                    "Choose this response",
                    key=f"choose_a_{message['comparison_id']}",
                    use_container_width=True
                ):
                    message["selected_model"] = message["model_a"]
                    st.rerun()

        with col_b:
            with st.container(border=True):
                if message["model_b"] is None:
                    st.markdown("**No second model**")
                    st.caption("Only one model returned a response.")
                else:
                    st.markdown(f"**{message['model_b']}**")
                    st.markdown(message["response_b"])

                    if st.button(
                        "Choose this response",
                        key=f"choose_b_{message['comparison_id']}",
                        use_container_width=True
                    ):
                        message["selected_model"] = message["model_b"]
                        st.rerun()

        if message.get("selected_model"):
            st.caption(
                f"Selected: {message['selected_model']}"
            )

    elif message["role"] == "assistant":
        with st.chat_message("assistant"):
            st.markdown(message["content"])

# -----------------------------
# Chat input and response
# -----------------------------
if prompt := st.chat_input("Type your message..."):

    messages.append({
        "role": "user",
        "content": prompt
    })

    # Show the user's message right away (the history loop above already ran,
    # so without this it only appears after the LLM calls finish)
    with st.chat_message("user"):
        st.markdown(prompt)

    # Reclassify after the new user message
    cluster = classify_session(messages)

    # Generate responses from both models
    with st.spinner("Getting model responses..."):
        responses = get_llm_responses(messages, cluster)

    response_items = list(responses.items())
    # Predict BEFORE the user selects anything, so it is never leaked
    predicted_model = predict_model(cluster, st.session_state.sessions)

    # Randomize left/right so the predicted model isn't always model A
    random.shuffle(response_items)

    # Always append a card so it never silently disappears
    # (st.warning/st.error before st.rerun() get wiped, so errors live in the card)
    if not response_items:
        response_items = [
            ("error", "⚠️ No model returned a response. Check API keys and model names.")
        ]

    messages.append({
        "role": "assistant",
        "comparison_id": str(uuid.uuid4()),
        "prompt": prompt,
        "cluster_id": cluster,

        "model_a": response_items[0][0],
        "response_a": response_items[0][1],

        "model_b": response_items[1][0] if len(response_items) > 1 else None,
        "response_b": response_items[1][1] if len(response_items) > 1 else None,

        "predicted_model": predicted_model,
        "selected_model": None
    })

    st.rerun()