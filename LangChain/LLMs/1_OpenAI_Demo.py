from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv() 
# Load environment variables from .env file 
# you dont need to assign a variable to this function, 
# it will automatically load the variables into your environment

llm = OpenAI(model_name="gpt-6-luna")
result = llm.invoke("Why are you Gay?")

print(result)