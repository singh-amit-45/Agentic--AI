import os
import uuid
from typing import Annotated, TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()


# ---------- Backend ----------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@st.cache_resource
def build_chatbot():
    # Set GEMINI_MODEL in .env to use the model from your old backend
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    )

    def chat_node(state: ChatState):
        return {"messages": [llm.invoke(state["messages"])]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)
    return graph.compile(checkpointer=InMemorySaver())


chatbot = build_chatbot()


# ---------- Helpers ----------

def to_text(content):
    """Turn model content (string or list of blocks) into plain text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def stream_reply(user_text, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    for chunk, _ in chatbot.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(chunk, AIMessageChunk):
            text = to_text(chunk.content)
            if text:
                yield text


# ---------- Frontend ----------

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state["history"] = []

st.sidebar.title("LangGraph Chatbot v2")
st.sidebar.write(f"Thread ID: {st.session_state['thread_id']}")

if st.sidebar.button("New Chat"):
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["history"] = []
    st.rerun()

for message in st.session_state["history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state["history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        reply = st.write_stream(
            stream_reply(user_input, st.session_state["thread_id"])
        )

    st.session_state["history"].append({"role": "assistant", "content": reply})