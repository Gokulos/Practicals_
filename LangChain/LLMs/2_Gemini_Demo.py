import os

from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv() 
# Load environment variables from .env file 
# you dont need to assign a variable to this function, 
# it will automatically load the variables into your environment

llm = GoogleGenerativeAI(model="gemini-flash-latest", thinking_level="low" )
result = llm.invoke("Why are you Gay?")

print(result)