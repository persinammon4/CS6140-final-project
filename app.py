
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
        4: "Genrating/Building", 5: "Troubleshooting", 6: "Creative writing",
        7: "Business and Education", 8: "Comparison and shopping"}
COLORS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'cyan', 'pink', 'black']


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

def get_llm_responses(messages, cluster_id):
    all_responses = {}
    for model in CLUSTERS[cluster_id]["top_models"]:
        client = CLIENTS[model]

        if model.startswith("gemini"):
            if model == "gemini-2.5-pro":
                model = "gemini-3.8-flash"
            elif model == "gemini-2.5-flash":
                model = "gemini-3.5-flash-lite"

            gemini_messages = [
            {
                "role": "user" if msg["role"] == "user" else "model",
                "parts": [{"text": msg["content"]}]
            }
            for msg in messages
]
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
            response = client.messages.create(
                model=model,
                max_tokens=1024,
                messages=messages
            )
            try:
                all_responses[model] = response.content[0].text
            except Exception as e:
                all_responses[model] = (
                    f"⚠️ Unable to generate response: {str(e)}"
                )
        elif model.startswith("o3"):
            response = client.responses.create(
                model=model,
                input=messages
            )
            try:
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
        models = top_two[top_two["cluster"] == i]["winning_model"].tolist()
        clusters[i] = {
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

# -----------------------------
# Classification
# -----------------------------
def classify_session(messages):
    """Classify a conversation using distance to closest k-means centroid."""

    user_text = " ".join(
        msg["content"].lower()
        for msg in messages
        if msg["role"] == "user"
    ) # takes all user messages until this point

    # codes, uniques = pd.factorize(user_text)

    # #embed it
    # model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    # emb = model.encode(list(uniques), batch_size=128, show_progress_bar=True,
    #                 normalize_embeddings=True).astype("float32")

    # # find distance
    # def dist(x,y):
    #     # dist between two points in space, Euclidean
    #     pass

    # scores = dict()

    # for cluster, info in CLUSTERS.items():
    #     scores[cluster] = dist(info["centroid"], emb)

    # return min(scores, key=scores.get) # returns cluster name
    return 0
    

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
                <div style="flex:1;">{cluster}</div>
                <b>{count}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    st.caption(
        f"Total sessions: {len(st.session_state.sessions)}"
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
            {cluster}
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption("Current session classification")

st.divider()

# Display chat history
if not messages:
    st.info("Start a conversation to determine its cluster.")

for message in messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# -----------------------------
# Chat input and response
# -----------------------------
if prompt := st.chat_input("Type your message..."):

    messages.append({
        "role": "user",
        "content": prompt
    })

    # Reclassify after the new user message
    cluster = classify_session(messages)

    # Generate a simple simulated response
    responses = get_llm_responses(messages, cluster)

    messages.append({
        "role": "assistant",
        "content": "\n\n".join(
        f"{model}: {response}"
        for model, response in responses.items()
        )
    })

    st.rerun()



