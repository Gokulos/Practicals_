from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

ChatModel = ChatGoogleGenerativeAI(model="gemini-flash-latest")

result = ChatModel.invoke("Name 10 famous people")

print(result.content)
