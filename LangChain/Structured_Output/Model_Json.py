from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

json_schema = {
    "title": "Inquiries",
    "description": "Structured information extracted from a customer inquiry.",
    "type": "object",
    "properties": {
        "To": {
            "type": "string",
            "minLength": 2,
            "description": "The recipient name, team, or department",
        },
        "From": {
            "type": "string",
            "minLength": 1,
            "description": "The sender's name",
        },
        "SenderEmail": {
            "type": ["string", "null"],
            "format": "email",
            "description": (
                "The sender's email address if mentioned, otherwise null"
            ),
        },
        "Subject": {
            "type": "string",
            "minLength": 3,
            "maxLength": 100,
            "description": "A short, descriptive subject line for the inquiry",
        },
        "Type": {
            "type": "string",
            "enum": ["Refund", "Support", "Sales", "Complaint", "General"],
            "description": "The main category of the inquiry",
        },
        "Priority": {
            "type": "string",
            "enum": ["Low", "Medium", "High", "Urgent"],
            "description": (
                "The urgency level based on the message tone and content"
            ),
        },
        "Summary": {
            "type": "string",
            "minLength": 10,
            "maxLength": 300,
            "description": "A 1-2 sentence summary of the inquiry",
        },
        "ActionItems": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": (
                "Specific next steps or requests the sender is asking for"
            ),
        },
        "Sentiment": {
            "type": "string",
            "enum": ["Positive", "Neutral", "Negative"],
            "description": "The overall emotional tone of the sender",
        },
        "OrderNumber": {
            "type": ["string", "null"],
            "pattern": "^ORD-\\d+$",
            "description": (
                "Order ID in the format ORD-12345, or null if not mentioned"
            ),
        },
    },
    "required": [
        "To",
        "From",
        "Subject",
        "Type",
        "Priority",
        "Summary",
        "ActionItems",
        "Sentiment",
    ],
}

structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke(
    "Hi Support, I'm Alice (alice@example.com). My order #ORD-48291 arrived"
    " damaged today and I need a full refund as soon as possible. Please confirm"
    " once it's processed."
)

print(result)
print("\nOrder Number:", result.get("OrderNumber"))
