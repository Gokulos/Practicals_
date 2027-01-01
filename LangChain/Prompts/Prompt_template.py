import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

#@st.cache_resource
#def load_model():
#    llm = HuggingFacePipeline.from_model_id(
#        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#        task="text-generation",
#        pipeline_kwargs={
#            "max_new_tokens": 256,
#            "do_sample": True,
#            "temperature": 1.7,
#        },
#    )
#    return ChatHuggingFace(llm=llm)

# model = load_model()

user_input_1 = st.selectbox("select the research paer", ["Attention is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "GPT-3: Language Models are Few-Shot Learners", "RoBERTa: A Robustly Optimized BERT Pretraining Approach", "XLNet: Generalized Autoregressive Pretraining for Language Understanding", "T5: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", "ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators", "DistilBERT: A Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter", "ERNIE: Enhanced Representation through Knowledge Integration"])

user_input_2 = st.selectbox("select the output type", ["beginner friendly", "code-oriented", "mathematical", "technical"])

user_input_3 = st.selectbox("Explanation Length", ["short(1-2 sentences)", "medium(3-4 sentences)", "long(detailed)"])

prompt = PromptTemplate( template="Act as a research paper explainer. Explain this research paper {user_input_1} in a way that is {user_input_2}. The explanation should be {user_input_3}. You should also provide examples and analogies to help the user understand the concepts. ",
    input_variables=["user_input_1", "user_input_2", "user_input_3"])

final = prompt.invoke({"user_input_1": user_input_1, "user_input_2": user_input_2, "user_input_3": user_input_3})

if st.button("Submit"):
  final = prompt.invoke({
      "user_input_1": user_input_1,
      "user_input_2": user_input_2,
      "user_input_3": user_input_3,
  })
  with st.spinner("Generating explanation..."):
    try:
      result = model.invoke(final)
      st.write(result.content.text)
    except Exception as e:
      st.error(f"Error: {e}")
