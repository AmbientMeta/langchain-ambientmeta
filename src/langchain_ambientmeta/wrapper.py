"""Privacy-aware LLM wrappers for LangChain.

These wrappers automatically sanitize PII from inputs and rehydrate
responses, ensuring sensitive data never reaches the LLM.
"""

from __future__ import annotations

from typing import Any, Iterator, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseLLM
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.outputs import Generation, LLMResult
from langchain_core.runnables import RunnableConfig
from pydantic import ConfigDict

from ambientmeta import AmbientMeta, AsyncAmbientMeta


class PrivacyLLM(BaseLLM):
    """A privacy-aware LLM wrapper that sanitizes PII before LLM calls.

    This wrapper intercepts all inputs, sanitizes PII using the AmbientMeta
    Privacy Gateway, forwards the sanitized text to the underlying LLM,
    and then rehydrates the response with original values.

    Example:
        from langchain_ambientmeta import PrivacyLLM
        from langchain_openai import ChatOpenAI

        llm = PrivacyLLM(
            llm=ChatOpenAI(model="gpt-4"),
            api_key="am_live_xxx",
        )

        # PII is automatically protected
        response = llm.invoke("Contact john@acme.com about the deal")
        # The LLM never sees the actual email address
    """

    llm: BaseLLM
    """The underlying LLM to wrap."""

    api_key: str
    """AmbientMeta API key."""

    base_url: str = "https://api.ambientmeta.com"
    """AmbientMeta API base URL."""

    entities: Optional[List[str]] = None
    """Entity types to detect. None means all types."""

    auto_rehydrate: bool = True
    """Whether to automatically rehydrate responses."""

    _client: Optional[AmbientMeta] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return f"privacy-{self.llm._llm_type}"

    @property
    def _client_instance(self) -> AmbientMeta:
        if self._client is None:
            self._client = AmbientMeta(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        return self._client

    def _sanitize_text(self, text: str) -> tuple[str, str]:
        """Sanitize text and return (sanitized_text, session_id)."""
        result = self._client_instance.sanitize(text, entities=self.entities)
        return result.sanitized, result.session_id

    def _rehydrate_text(self, text: str, session_id: str) -> str:
        """Rehydrate text using the session ID."""
        result = self._client_instance.rehydrate(text, session_id)
        return result.text

    def _sanitize_input(self, input_text: str) -> tuple[str, str]:
        """Sanitize input text, returning sanitized text and session ID."""
        return self._sanitize_text(input_text)

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate responses with automatic PII protection."""
        sanitized_prompts = []
        session_ids = []

        # Sanitize all prompts
        for prompt in prompts:
            sanitized, session_id = self._sanitize_text(prompt)
            sanitized_prompts.append(sanitized)
            session_ids.append(session_id)

        # Call the underlying LLM with sanitized prompts
        result = self.llm._generate(
            sanitized_prompts,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

        # Rehydrate responses if enabled
        if self.auto_rehydrate:
            for i, generations in enumerate(result.generations):
                session_id = session_ids[i] if i < len(session_ids) else session_ids[-1]
                for gen in generations:
                    gen.text = self._rehydrate_text(gen.text, session_id)

        return result

    def invoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Invoke the LLM with automatic PII protection."""
        # Convert input to string
        if isinstance(input, str):
            input_text = input
        elif isinstance(input, list):
            # List of messages
            input_text = "\n".join(
                m.content if isinstance(m, BaseMessage) else str(m)
                for m in input
            )
        else:
            input_text = str(input)

        # Sanitize input
        sanitized, session_id = self._sanitize_text(input_text)

        # Call underlying LLM
        response = self.llm.invoke(sanitized, config=config, stop=stop, **kwargs)

        # Extract text from response
        if isinstance(response, str):
            response_text = response
        elif isinstance(response, BaseMessage):
            response_text = response.content
        else:
            response_text = str(response)

        # Rehydrate if enabled
        if self.auto_rehydrate:
            return self._rehydrate_text(response_text, session_id)

        return response_text

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "llm": self.llm._identifying_params,
            "entities": self.entities,
            "auto_rehydrate": self.auto_rehydrate,
        }


class AsyncPrivacyLLM(BaseLLM):
    """Async version of PrivacyLLM for async LangChain operations.

    Example:
        from langchain_ambientmeta import AsyncPrivacyLLM
        from langchain_openai import ChatOpenAI

        llm = AsyncPrivacyLLM(
            llm=ChatOpenAI(model="gpt-4"),
            api_key="am_live_xxx",
        )

        response = await llm.ainvoke("Contact john@acme.com")
    """

    llm: BaseLLM
    """The underlying LLM to wrap."""

    api_key: str
    """AmbientMeta API key."""

    base_url: str = "https://api.ambientmeta.com"
    """AmbientMeta API base URL."""

    entities: Optional[List[str]] = None
    """Entity types to detect. None means all types."""

    auto_rehydrate: bool = True
    """Whether to automatically rehydrate responses."""

    _client: Optional[AsyncAmbientMeta] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return f"async-privacy-{self.llm._llm_type}"

    def _get_client(self) -> AsyncAmbientMeta:
        """Get or create the async AmbientMeta client."""
        if self._client is None:
            self._client = AsyncAmbientMeta(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        return self._client

    async def _sanitize_text(self, text: str) -> tuple[str, str]:
        """Sanitize text and return (sanitized_text, session_id)."""
        client = self._get_client()
        result = await client.sanitize(text, entities=self.entities)
        return result.sanitized, result.session_id

    async def _rehydrate_text(self, text: str, session_id: str) -> str:
        """Rehydrate text using the session ID."""
        client = self._get_client()
        result = await client.rehydrate(text, session_id)
        return result.text

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Sync generate - raises error, use ainvoke instead."""
        raise NotImplementedError(
            "AsyncPrivacyLLM does not support sync operations. "
            "Use ainvoke() or agenerate() instead."
        )

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Async invoke the LLM with automatic PII protection."""
        # Convert input to string
        if isinstance(input, str):
            input_text = input
        elif isinstance(input, list):
            input_text = "\n".join(
                m.content if isinstance(m, BaseMessage) else str(m)
                for m in input
            )
        else:
            input_text = str(input)

        # Sanitize input
        sanitized, session_id = await self._sanitize_text(input_text)

        # Call underlying LLM
        response = await self.llm.ainvoke(sanitized, config=config, stop=stop, **kwargs)

        # Extract text from response
        if isinstance(response, str):
            response_text = response
        elif isinstance(response, BaseMessage):
            response_text = response.content
        else:
            response_text = str(response)

        # Rehydrate if enabled
        if self.auto_rehydrate:
            return await self._rehydrate_text(response_text, session_id)

        return response_text

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "llm": self.llm._identifying_params,
            "entities": self.entities,
            "auto_rehydrate": self.auto_rehydrate,
        }
