from openai import OpenAI

from oepnv_knowledge_assistant.ingestion import Chunk


def build_context(chunks: list[tuple[Chunk, float]]) -> str:
    result = ""
    quote_id = 1
    for chunk, _ in chunks:
        result += f"[{quote_id}]\n"
        result += f"Source: {chunk.source}\n"
        result += f"Chunk ID: {chunk.id}\n\n"
        result += chunk.text + "\n"
        result += "---\n"
        quote_id += 1
    return result


def generate_answer(
    client: OpenAI, model: str, question: str, chunks: list[tuple[Chunk, float]]
) -> str:
    context = build_context(chunks)
    prompt = f"""Use the following retrieved context to answer the user's question.

    Context:
    {context}

    Question:
    {question}"""
    instructions = "Act as a public transport knowledge assistant based in Germany. "
    instructions += "Base factual answers ONLY on the supplied reference material. "
    instructions += "Cite supporting chunks using their assigned identifiers inline using square brackets like [1]. "
    instructions += "Acknowledge when the context is insufficient. "
    instructions += "Avoid inventing references or unsupported facts."
    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=prompt,
    )
    raw_chunks = [chunk for chunk, _ in chunks]
    sources_footer = "\n".join(
        f"[{i + 1}] {chunk.source} - Chunk {chunk.id}"
        for i, chunk in enumerate(raw_chunks)
    )
    return f"{response.output_text}\n\nSources:\n{sources_footer}"
