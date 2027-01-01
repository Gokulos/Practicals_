import os
os.environ["HF_HOME"] = "D:/Study/Tutorials/Practicals/LangChain/Models/huggingface"

import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

@st.cache_resource
def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 256,
            "do_sample": True,
            "temperature": 1.7,
        },
    )
    return ChatHuggingFace(llm=llm)

st.header("Chat with TinyLlama-1.1B-Chat-v1.0")
model = load_model()

user_input = st.text_input("Enter your prompt")

if st.button("Submit"):
    if user_input.strip():
        with st.spinner("Generating response..."):
            result = model.invoke(user_input)
            raw = result.content
            output = raw.split("<|assistant|>")[-1].strip() if "<|assistant|>" in raw else raw.strip()
            st.write(output if output else "Model returned an empty response.")
    else:
        st.warning("Please enter a prompt first.")
