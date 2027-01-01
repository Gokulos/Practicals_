from typing import Literal, Optional
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, EmailStr, Field, field_validator

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")


class Inquiries(BaseModel):
  To: str = Field(
      min_length=2, description="The recipient name, team, or department"
  )
  From: str = Field(min_length=1, description="The sender's name")
  SenderEmail: Optional[EmailStr] = Field(
      default=None,
      description="The sender's email address if mentioned, otherwise null",
  )
  Subject: str = Field(
      min_length=3,
      max_length=100,
      description="A short, descriptive subject line for the inquiry",
  )
  Type: Literal["Refund", "Support", "Sales", "Complaint", "General"] = Field(
      description="The main category of the inquiry"
  )
  Priority: Literal["Low", "Medium", "High", "Urgent"] = Field(
      description="The urgency level based on the message tone and content"
  )
  Summary: str = Field(
      min_length=10,
      max_length=300,
      description="A 1-2 sentence summary of the inquiry",
  )
  ActionItems: list[str] = Field(
      min_length=1,
      description="Specific next steps or requests the sender is asking for",
  )
  Sentiment: Literal["Positive", "Neutral", "Negative"] = Field(
      description="The overall emotional tone of the sender"
  )
  OrderNumber: Optional[str] = Field(
      default=None,
      pattern=r"^ORD-\d+$",
      description="Order ID in the format ORD-12345, or null if not mentioned",
  )
  @field_validator("To", "From", "Subject", "Summary")
  @classmethod
  def strip_and_check_empty(cls, value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
      raise ValueError("Field cannot be blank or whitespace only")
    return cleaned


structured_model = model.with_structured_output(Inquiries)

result = structured_model.invoke(
    "Hi Support, I'm Alice (alice@example.com). My order #ORD-48291 arrived"
    " damaged today and I need a full refund as soon as possible. Please confirm"
    " once it's processed."
)

print(result)
print("\nOrder Number:", result.OrderNumber)
print("As dict:", result.model_dump())
