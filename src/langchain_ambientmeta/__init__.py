"""LangChain integration for AmbientMeta Privacy Gateway.

This package provides LangChain-compatible wrappers that automatically
sanitize PII before sending to LLMs and rehydrate responses.

Usage:
    from langchain_ambientmeta import PrivacyLLM
    from langchain_openai import ChatOpenAI

    # Wrap any LangChain LLM
    llm = PrivacyLLM(
        llm=ChatOpenAI(),
        api_key="am_...",
    )

    # PII is automatically sanitized before the LLM call
    # and restored in the response
    response = llm.invoke("Email john@example.com about the meeting")
"""

from langchain_ambientmeta.wrapper import PrivacyLLM, AsyncPrivacyLLM
from langchain_ambientmeta.callback import PrivacyCallbackHandler

__all__ = ["PrivacyLLM", "AsyncPrivacyLLM", "PrivacyCallbackHandler"]
__version__ = "0.1.0"
