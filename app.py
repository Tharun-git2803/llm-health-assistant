from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.messages import HumanMessage,AIMessage 
import streamlit as st 


st.set_page_config(page_title="AI Health Assistant")

st.title("🩺 AI Health Assistant")
st.write("Describe your symptoms and get AI-powered health guidance.")


prompt=ChatPromptTemplate([("system","""I have given u a role like ur a doctor with 10 years of experience and when paticent tell what semtams they have u should say what decise they may have you should give some suggestions to solve there probelem and and some medications to cure there problem give answer in point wise and with clear explanation  lines of answer  """),
                           MessagesPlaceholder(variable_name="chat_history"),
                           ("human","{question}")])
with open ("grokapi.txt","r") as f:
    api_key=f.read().strip() 

# model
model=ChatGroq(
    model="llama-3.3-70b-versatile",
               groq_api_key=api_key,
               temperature=0.7)
# output
output=StrOutputParser()


# memory
memory=ChatMessageHistory()

chain=prompt|model|output


def ans(question:str):
    res=chain.invoke({"question":question,
                      "chat_history":memory.messages})
    
    memory.add_message(HumanMessage(content=question))
    memory.add_message(AIMessage(content=res))
    return res 

inpu=st.chat_input("Enter symtams")

if inpu:
    an=ans(inpu)
    st.write(an)
else:
    st.write("enter something")
    

