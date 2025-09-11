import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()
# Initialize LLM
llm = ChatGroq(
    model_name="llama-3.1-8b-instant"
)  # or llama3-70b if your key allows it)

# Load prompt template
prompt = PromptTemplate(
    input_variables=["question"],
    template="You are a helpful information assistant. Answer the user's question clearly and concisely.\n Question:{question} \n Answer:"
)

# Output parser
parser = StrOutputParser()

# Chain: Prompt → LLM → Parser
chain: Runnable = prompt | llm | parser

# Streamlit UI
st.set_page_config(page_title="Groq Chatbot", page_icon="🤖")
st.markdown("<h1 style='text-align: center;'>🤖🤖 INFOBOT 🤖🤖</h1>", unsafe_allow_html=True)
st.title("Chatbot Application for Answering Queries.")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask something..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run the LangChain
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke({"question": prompt})
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
