"""LangChain chain for analyzing prompts/images and generating music descriptions."""

import base64

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from music_generation.config import settings

SYSTEM_PROMPT = """You are a music composition director. Given a user's text description \
and/or images, produce a detailed music generation prompt.

Your output must be a single, detailed paragraph describing the music to generate. Include:
- Genre and sub-genre
- Mood and emotional tone
- Tempo (BPM range)
- Key instruments and sounds
- Dynamics and energy arc (e.g., "starts soft, builds to a crescendo")
- Any vocal style if applicable (e.g., "no vocals", "ethereal choir")

Be specific and vivid. Your description will be fed directly to a music generation model.
Do NOT include any preamble, headers, or bullet points — just the description paragraph."""

TEXT_ONLY_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_prompt}"),
])


def _get_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
    )


def _encode_image(image_bytes: bytes, mime_type: str = "image/png") -> dict:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
    }


def generate_music_description(
    user_prompt: str | None = None,
    image_bytes: bytes | None = None,
    image_mime_type: str = "image/png",
) -> str:
    """Analyze user prompt and/or image to produce a music generation description.

    Args:
        user_prompt: Text description of desired music.
        image_bytes: Raw bytes of an uploaded image.
        image_mime_type: MIME type of the image.

    Returns:
        A detailed music description string for the generation backend.
    """
    llm = _get_llm()

    if image_bytes and user_prompt:
        # Multimodal: image + text
        message = HumanMessage(
            content=[
                {"type": "text", "text": (
                    f"Based on the following image and this description: '{user_prompt}', "
                    "create a detailed music generation prompt."
                )},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image_mime_type};base64,"
                        f"{base64.b64encode(image_bytes).decode('utf-8')}",
                    },
                },
            ]
        )
        chain = llm | StrOutputParser()
        return chain.invoke([
            HumanMessage(content=[{"type": "text", "text": SYSTEM_PROMPT}]),
            message,
        ])
    elif image_bytes:
        # Image only
        message = HumanMessage(
            content=[
                {"type": "text", "text": (
                    "Analyze this image — extract the mood, emotion, colors, and theme. "
                    "Then create a detailed music generation prompt inspired by it."
                )},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image_mime_type};base64,"
                        f"{base64.b64encode(image_bytes).decode('utf-8')}",
                    },
                },
            ]
        )
        chain = llm | StrOutputParser()
        return chain.invoke([
            HumanMessage(content=[{"type": "text", "text": SYSTEM_PROMPT}]),
            message,
        ])
    elif user_prompt:
        # Text only
        chain = TEXT_ONLY_TEMPLATE | llm | StrOutputParser()
        return chain.invoke({"user_prompt": user_prompt})
    else:
        raise ValueError("At least one of user_prompt or image_bytes must be provided.")
