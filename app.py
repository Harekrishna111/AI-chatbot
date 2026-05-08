import streamlit as st
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import os
import random

# ------------------------------------
# Absolute Paths
# ------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(BASE_DIR, "chunks.pkl")

# ------------------------------------
# Load FAISS + Chunks
# ------------------------------------
try:
    index = faiss.read_index(FAISS_INDEX_PATH)
    chunks = pickle.load(open(CHUNKS_PATH, "rb"))
except Exception as e:
    st.error("❌ FAISS vector database not found!")
    st.write("👉 Missing files:")
    st.write(FAISS_INDEX_PATH)
    st.write(CHUNKS_PATH)
    st.stop()

# ------------------------------------
# Load Embedding Model (GPU)
# ------------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

# ------------------------------------
# Greeting Dictionary
# ------------------------------------
greetings = {
    ("hi", "hello", "hey", "hlo", "hola", "yo", "hey there"): [
        "Hello! 👋 How can I help you today?",
        "Hi there! 😊 What would you like to know?",
        "Hey! Ready when you are!",
        "Hello! Ask me anything."
    ],

    ("good morning",): [
        "Good Morning! ☀️ How can I assist you?",
    ],

    ("good afternoon",): [
        "Good Afternoon! 🌤️ How can I help you?"
    ],

    ("good evening",): [
        "Good Evening! 🌙 What can I do for you?"
    ],

    ("how are you", "how r u", "how are u"): [
        "I'm doing great! Thanks for asking 😊",
        "I'm functioning perfectly! How can I help you?"
    ],

    ("what's up", "wassup", "sup"): [
        "All good here! What about you? 😄",
        "Just here helping you. What's up?"
    ]
}

# ------------------------------------
# Greeting Detector (NO false triggers)
# ------------------------------------
def is_greeting(q):
    q = q.lower().strip()
    words = q.split()

    for keys, replies in greetings.items():
        for k in keys:
            k = k.lower()

            # exact full match
            if q == k:
                return random.choice(replies)

            # exact word match
            if k in words:
                return random.choice(replies)

            # starts with greeting
            if q.startswith(k + " "):
                return random.choice(replies)

            # ends with greeting
            if q.endswith(" " + k):
                return random.choice(replies)

    return None


# ------------------------------------
# Main Answer Generator (RAG + Greetings)
# ------------------------------------
def get_answer(question):

    # First check greeting/small talk
    greet_reply = is_greeting(question)
    if greet_reply:
        return greet_reply

    # FAISS retrieval
    embed = model.encode([question], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(embed, 3)

    answer = "### 🔎 Top matching information:\n\n"

    for idx in indices[0]:
        if idx < len(chunks):
            answer += f"- {chunks[idx]}\n\n"

    return answer.strip()


# ------------------------------------
# Streamlit UI Setup
# ------------------------------------
st.set_page_config(page_title="Smart RAG Chatbot", layout="centered")

st.markdown("""
    <h1 style='text-align:center; color:#2E86C1;'>🤖 Smart RAG Chatbot</h1>
    <p style='text-align:center;'>Ask anything — I’ll search your knowledge base and reply.</p>
""", unsafe_allow_html=True)

# Custom CSS
st.markdown("""
<style>
.chat-bubble-user {
    float: right;
    background: #C5E1F5;
    color: black;
    padding: 12px;
    border-radius: 12px;
    margin-bottom: 8px;
    max-width: 70%;
    text-align: right;
    box-shadow: 0px 1px 3px rgba(0,0,0,0.15);
}
.chat-bubble-bot {
    float: left;
    background: #EBF5FB;
    color: black;
    padding: 12px;
    border-radius: 12px;
    margin-bottom: 16px;
    max-width: 70%;
    text-align: left;
    box-shadow: 0px 1px 3px rgba(0,0,0,0.15);
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------
# Chat History
# ------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display past messages
for chat in st.session_state.chat_history:
    st.markdown(f"<div class='chat-bubble-user'><b>You:</b><br>{chat['user']}</div>",
                unsafe_allow_html=True)
    st.markdown("<div style='clear: both;'></div>", unsafe_allow_html=True)

    st.markdown(f"<div class='chat-bubble-bot'><b>Bot:</b><br>{chat['bot']}</div>",
                unsafe_allow_html=True)
    st.markdown("<div style='clear: both;'></div>", unsafe_allow_html=True)


# ------------------------------------
# Input handler
# ------------------------------------
def handle_send():
    question = st.session_state.input_box.strip()
    if question:
        reply = get_answer(question)
        st.session_state.chat_history.append({
            "user": question,
            "bot": reply
        })
    st.session_state.input_box = ""  # Clear textbox


st.text_input("Type your message:", key="input_box", on_change=handle_send)
