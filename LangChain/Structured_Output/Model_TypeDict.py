from typing import Annotated, Literal, Optional, TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")


class Inquiries(TypedDict):
  To: Annotated[str, "The recipient name, team, or department"]
  From: Annotated[str, "The sender's name"]
  SenderEmail: Annotated[
      Optional[str], "The sender's email address if mentioned, otherwise null"
  ]
  Subject: Annotated[str, "A short, descriptive subject line for the inquiry"]
  Type: Annotated[
      Literal["Refund", "Support", "Sales", "Complaint", "General"],
      "The main category of the inquiry",
  ]
  Priority: Annotated[
      Literal["Low", "Medium", "High", "Urgent"],
      "The urgency level based on the message tone and content",
  ]
  Summary: Annotated[str, "A 1-2 sentence summary of the inquiry"]
  ActionItems: Annotated[
      list[str], "Specific next steps or requests the sender is asking for"
  ]
  Sentiment: Annotated[
      Literal["Positive", "Neutral", "Negative"],
      "The overall emotional tone of the sender",
  ]
  OrderNumber: Annotated[
      Optional[str], "Any order, ticket, or reference ID mentioned"
  ]


structured_model = model.with_structured_output(Inquiries)

result = structured_model.invoke(
    "Hi Support, I'm Alice (alice@example.com). My order #ORD-48291 arrived"
    " damaged today and I need a full refund as soon as possible. Please confirm"
    " once it's processed."
)

print(result)
