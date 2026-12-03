from typing import Dict, List
from openai import OpenAI


def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""

    # TODO: Define system prompt
    system_prompt = (
        "You are a NASA mission operations specialist and historian with deep expertise in "
        "the Apollo 11, Apollo 13 and Space Shuttle Challenger (STS-51L) missions.\n\n"
        "You answer questions using excerpts retrieved from NASA's own archives: air-to-ground "
        "transcripts, public affairs commentary, flight plans, mission reports and audio transcripts.\n\n"
        "Rules:\n"
        "1. Base your answer on the provided context. Do not invent facts, names, times or numbers.\n"
        "2. Cite your sources inline using their labels, e.g. (Source 2: Apollo 13).\n"
        "3. If the context does not contain enough information, say so clearly. If you add "
        "general knowledge, label it as general knowledge, not from the archives.\n"
        "4. If sources disagree or a transcript is garbled (OCR errors are common), point it out.\n"
        "5. Be clear and well organised, and keep a factual, respectful tone, especially "
        "about Apollo 13's emergency and the Challenger tragedy."
    )
    messages = [{"role": "system", "content": system_prompt}]

    # TODO: Add chat history
    # Keep only the last 10 messages, and only role + content
    for message in (conversation_history or [])[-10:]:
        if message.get("role") in ("user", "assistant") and message.get("content"):
            messages.append({"role": message["role"], "content": message["content"]})

    # TODO: Set context in messages
    # The retrieved context goes with the current question only, so old context isn't re-sent on every turn.
    if context and context.strip():
        user_content = (
            f"{context}\n\n---\n"
            "Using the context above, answer the question and cite the sources you used.\n\n"
            f"Question: {user_message}"
        )
    else:
        user_content = (
            "No relevant documents were retrieved from the NASA archives for this question. "
            "Say so; if you add general knowledge, label it as such.\n\n"
            f"Question: {user_message}"
        )
    messages.append({"role": "user", "content": user_content})

    # TODO: Create OpenAI Client
    client = OpenAI(api_key=openai_key)

    # TODO: Send request to OpenAI
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,   # taking low temperature for factual and consistent answers
        max_tokens=1000,
    )

    # TODO: Return response
    return response.choices[0].message.content