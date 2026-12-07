import os

from dotenv import load_dotenv
from openai import OpenAI

from . import embeddings

documents = [
    (
        "GTFS defines a standard format for exchanging "
        "public transportation schedules and geographic information."
    ),
    (
        "The stops.txt file describes transit stops and stations, "
        "including their geographic coordinates."
    ),
    "The routes.txt file describes transit routes.",
    "The trips.txt file describes individual trips along routes.",
    (
        "The stop_times.txt file specifies arrival and departure "
        "times at stops for individual trips."
    ),
    ("GTFS Realtime provides vehicle positions, trip updates and service alerts."),
    (
        "NeTEx is a European standard for exchanging "
        "public transport network and timetable data."
    ),
    ("SIRI is a standard for exchanging real-time public transport information."),
    "PostgreSQL is a relational database management system.",
    (
        "A transformer uses attention mechanisms to process "
        "relationships between tokens."
    ),
]


def main() -> None:

    load_dotenv()
    client = OpenAI()

    embedding_model = os.environ["EMBEDDING_MODEL"]
    document_embeddings = embeddings.embed_texts(client, embedding_model, documents)

    question = input("Enter your query: ")
    print(
        embeddings.search(
            question, documents, document_embeddings, client, embedding_model
        )
    )


if __name__ == "__main__":
    main()
