import os

from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:

    load_dotenv()
    client = OpenAI()

    model = os.environ["OPENAI_MODEL"]
    instructions = (
        "You are a public transport technical assistant for "
        "a transport company based in Germany"
    )
    question = input("Enter your query: ")

    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=question,
    )

    print(response.output_text)
    print(response.usage)


if __name__ == "__main__":
    main()
