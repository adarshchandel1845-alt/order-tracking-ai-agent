import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env
load_dotenv()

# Get Gemini API key
API_KEY = os.getenv("GEMINI_API_KEY")

# Check if API key exists
if not API_KEY:
    raise ValueError("Gemini API key not found. Check your .env file.")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)

# Select Gemini model
MODEL = "gemini-3.8-flash"

# Sample order database

orders = {
    "A123": {
        "customer": "Rahul",
        "status": "Shipped",
        "expected_delivery": "Tomorrow"
    },
    "A124": {
        "customer": "Aman",
        "status": "Processing",
        "expected_delivery": "Not available yet"
    },
    "A125": {
        "customer": "Priya",
        "status": "Delivered",
        "expected_delivery": "Already delivered"
    },
    "A126": {
        "customer": "Rohan",
        "status": "Out for delivery",
        "expected_delivery": "Today"
    },
    "A127": {
        "customer": "Neha",
        "status": "Cancelled",
        "expected_delivery": "Not applicable"
    }
}

# Function to look up order status

def lookup_order_status(order_id: str) -> dict:

    if order_id in orders:
        return {
            "found": True,
            "order_id": order_id,
            **orders[order_id]
        }

    else:
        return {
            "found": False,
            "order_id": order_id,
            "message": "Order not found"
        }

    # Define the tool schema for Gemini

lookup_order_tool = {
    "name": "lookup_order_status",
    "description": "Look up the current status and expected delivery of an order using its order ID.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "STRING",
                "description": "The unique ID of the order, for example A123."
            }
        },
        "required": ["order_id"]
    }
}

# Connect the function tool to Gemini

tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(**lookup_order_tool)
    ]
)

config = types.GenerateContentConfig(
    tools=[tool]
)

# User query
user_query = input("Enter your order ID: ")
user_query = f"What is the status of order {user_query}?"

# Send request to Gemini

response = client.models.generate_content(
    model=MODEL,
    contents=user_query,
    config=config
)

print("\nGemini Response:")
print(response)

# Handle Gemini function calling

if response.function_calls:

    for function_call in response.function_calls:

        if function_call.name == "lookup_order_status":

            print("\nExecuting order lookup...")

            function_result = lookup_order_status(
                **function_call.args
            )

            print("\nFunction Result:")
            print(function_result)

            # Send function result back to Gemini
            function_response = types.Part.from_function_response(
                name=function_call.name,
                response=function_result
            )

            final_response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=user_query)]
                    ),
                    response.candidates[0].content,
                    types.Content(
                        role="user",
                        parts=[function_response]
                    )
                ]
            )

            print("\nFinal Gemini Answer:")
            print(final_response.text)

else:
    print("\nGemini did not request a function call.")
    print(response.text)