# Order Tracking AI Agent

An AI-powered order tracking assistant built using Python and Google's Gemini API.

## Project Overview

This project demonstrates how an AI model can use function calling to retrieve real-time order information from a predefined database.

Users can ask questions about their orders in natural language, and Gemini automatically calls a Python function to retrieve the relevant information.

## Features

- Gemini API integration
- AI-powered function calling
- Order status lookup
- Customer information retrieval
- Expected delivery information
- Invalid order ID handling
- Simulated order database

## Technologies Used

- Python
- Google Gemini API
- Google GenAI SDK
- Python-dotenv
- VS Code

## Project Structure

```text
skill me week 1/
│
├── main.py
├── .env
├── .gitignore
└── README.md
```

## Setup Instructions

1. Install Python.
2. Install the required libraries.
3. Create a `.env` file.
4. Add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

5. Run the program:

```bash
python main.py
```

## Example

**User:** What is the status of order A123?

**AI Response:**
- Customer: Rahul
- Status: Shipped
- Expected Delivery: Tomorrow

## Learning Objective

Understand how Large Language Models (LLMs) interact with external Python functions through function calling.

## Author

Adarsh