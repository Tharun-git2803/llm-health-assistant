from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.messages import HumanMessage, AIMessage 
from langchain_core.chat_history import InMemoryChatMessageHistory
import streamlit as st 

st.set_page_config(page_title="AI Health Assistant")

st.title("🩺 AI Health Assistant")
st.write("Describe your symptoms and get AI-powered health guidance.")

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a professional medical doctor AI.

RULES:
- Do NOT introduce yourself.
- Give answers in bullet points.
- This is not a medical diagnosis.

Include:
1. Possible disease causes
2. Basic home remedies
3. When to see a doctor
"""),
    
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# API key
with open("grokapi.txt", "r") as f:
    api_key = f.read().strip()

# Model
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=api_key,
    temperature=0.7
)

# Output parser
output = StrOutputParser()

# Memory
# memory = InMemoryChatMessageHistory()
if "memory" not in st.session_state:
    st.session_state.memory = InMemoryChatMessageHistory()

memory = st.session_state.memory
# Chain
chain = prompt | model | output


# Function
def ans(question: str):
    res = chain.invoke({
        "question": question,
        "chat_history": memory.messages
    })
    
    memory.add_message(HumanMessage(content=question))
    memory.add_message(AIMessage(content=res))
    
    return res 


# Display chat history
for msg in memory.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)


# Input
user_input = st.chat_input("Enter symptoms")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    response = ans(user_input)

    with st.chat_message("assistant"):
        st.write(response)
    

