import os
from dotenv import load_dotenv
from langchain.chat_models import AzureChatOpenAI
from openai import AzureOpenAI
from langchain.prompts import PromptTemplate
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda

load_dotenv()
 
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT_CHAT = os.getenv("AZURE_DEPLOYMENT_CHAT")
DEPLOYMENT_EMBED = os.getenv("AZURE_DEPLOYMENT_EMBED")
AZURE_OPENAI_API_KEY=os.getenv("AZURE_OPENAI_API_KEY")

llm= AzureChatOpenAI(
        deployment_name=DEPLOYMENT_CHAT,        # Azure deployment name    # Azure OpenAI API version
        azure_endpoint=AZURE_OPENAI_ENDPOINT,  # endpoint
        openai_api_key=AZURE_OPENAI_API_KEY,
        api_version="2024-02-01") 

sql_prompt = PromptTemplate.from_template("""
You are an expert data analyst. Convert the user's request into a valid SQL query.

User request: {user_query}

Respond with ONLY the SQL query.
""")
chain=sql_prompt | llm


class MyState(dict):
    pass

graph=StateGraph(MyState)

def get_user_query(state:MyState):
    query = input("📝 Enter your natural language query: ")
    return {**state,"user_query": query}

def generate_SQL(state:MyState):
    
    return state

graph=StateGraph(MyState)
graph.add_node("get_user_query",RunnableLambda(get_user_query))
graph.add_node("generate_SQL",RunnableLambda(generate_SQL))

graph.set_entry_point("get_user_query")
graph.add_edge("get_user_query","generate_SQL")
graph.add_edge("generate_SQL",END)

app=graph.compile()
print(app.invoke(MyState()))
