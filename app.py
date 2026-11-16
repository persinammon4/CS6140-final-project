
import streamlit as st
from collections import Counter
import uuid
import numpy as np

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

# for interpretability, will need to label the clusters
# as something on why they were clustered together, 
# with optimal k as found out in EDA by Kayla

CLUSTERS = {
    "Billing": {
        "color": "#3498DB",
        "keywords": [
            "payment", "bill", "billing", "charge",
            "refund", "invoice", "price", "subscription"
        ],
        "response": "I can help you with billing and payment questions."
    },
    "Technical Support": {
        "color": "#E67E22",
        "keywords": [
            "error", "bug", "crash", "broken",
            "technical", "software", "install", "code"
        ],
        "response": "Let's troubleshoot that technical issue."
    },
    "Account Access": {
        "color": "#9B59B6",
        "keywords": [
            "password", "login", "account", "locked",
            "sign in", "username", "authentication"
        ],
        "response": "I can help you recover access to your account."
    },
    "Product Feedback": {
        "color": "#27AE60",
        "keywords": [
            "feature", "suggestion", "feedback", "improve",
            "recommend", "design", "experience"
        ],
        "response": "Thanks for sharing your feedback! I'd love to hear more."
    },
    "Other": {
        "color": "#95A5A6",
        "keywords": [],
        "response": "Thanks for reaching out! How else can I help?"
    }
}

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
    """Classify a conversation using keyword frequency."""

    user_text = " ".join(
        msg["content"].lower()
        for msg in messages
        if msg["role"] == "user"
    )

    scores = {}

    for cluster, info in CLUSTERS.items():
        if cluster == "Other":
            continue

        # replace with softmax to output probabilities of each
        # class, instead of using keyword tallies
        scores[cluster] = sum(
            user_text.count(keyword)
            for keyword in info["keywords"]
        )

    if not scores or max(scores.values()) == 0:
        return "Other"

    return max(scores, key=scores.get)


def get_cluster_color(cluster):
    return CLUSTERS[cluster]["color"]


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
color = get_cluster_color(cluster)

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
    response = CLUSTERS[cluster]["response"]

    messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()
