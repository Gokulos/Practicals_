import os
os.environ["HF_HOME"] = "D:/Study/Tutorials/Practicals/LangChain/Models/huggingface"
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
    )
    return ChatHuggingFace(llm=llm)

model = load_model()

chat_history = [ SystemMessage("You are a helpful AI assisstant")
]

while True:
    user_input = input("Human Message: ")
    if user_input == "exit":
        break
    else:
        chat_history.append(HumanMessage(user_input))
        result = model.invoke(chat_history)
        print("AI Message: {Message}".format(Message = result.content))
        chat_history.append(AIMessage(result.content))
        print(chat_history)

