import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

model = os.getenv("OPENAI_MODEL", "gpt-6.2-astra")
instructions = "You are a public transport technical assistant for\
    a transport company based in Germany"
question = input("Enter your query: ")

response = client.responses.create(
    model=model,
    instructions=instructions,
    input=question,
)

print(response.output_text)
print(response.usage)
