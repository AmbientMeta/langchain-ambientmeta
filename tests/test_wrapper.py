"""Tests for langchain-ambientmeta wrapper."""

from typing import Any, List, Optional
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, LLMResult


class FakeLLM(BaseLLM):
    """A minimal fake LLM for testing that satisfies Pydantic validation."""

    response: str = "fake response"

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        return LLMResult(
            generations=[[Generation(text=self.response)] for _ in prompts]
        )


class TestPrivacyLLM:
    """Tests for the synchronous PrivacyLLM wrapper."""

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_sanitize_text(self, mock_client_class):
        """Test that text is sanitized before LLM call."""
        from langchain_ambientmeta import PrivacyLLM

        # Mock the AmbientMeta client
        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1] about the meeting",
            session_id="ses_123",
        )
        mock_client.rehydrate.return_value = MagicMock(
            text="I'll contact john@example.com tomorrow",
        )
        mock_client_class.return_value = mock_client

        # Create a real BaseLLM subclass as the underlying LLM
        fake_llm = FakeLLM(response="I'll contact [EMAIL_1] tomorrow")

        # Create wrapper
        wrapper = PrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
        )

        # Invoke
        result = wrapper.invoke("Email john@example.com about the meeting")

        # Verify sanitization was called
        mock_client.sanitize.assert_called_once_with(
            "Email john@example.com about the meeting",
            entities=None,
        )

        # Verify rehydration was called
        mock_client.rehydrate.assert_called_once()

        # Verify result is rehydrated
        assert "john@example.com" in result

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_auto_rehydrate_disabled(self, mock_client_class):
        """Test that rehydration can be disabled."""
        from langchain_ambientmeta import PrivacyLLM

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1]",
            session_id="ses_123",
        )
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM(response="Response with [EMAIL_1]")

        wrapper = PrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
            auto_rehydrate=False,
        )

        result = wrapper.invoke("Email john@example.com")

        # Rehydrate should not be called
        mock_client.rehydrate.assert_not_called()

        # Result should still have placeholder
        assert "[EMAIL_1]" in result

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_custom_entities(self, mock_client_class):
        """Test that custom entity types can be specified."""
        from langchain_ambientmeta import PrivacyLLM

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1]",
            session_id="ses_123",
        )
        mock_client.rehydrate.return_value = MagicMock(text="Email john@example.com")
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM(response="Email [EMAIL_1]")

        wrapper = PrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
            entities=["EMAIL", "PHONE"],
        )

        wrapper.invoke("Email john@example.com")

        # Verify entities were passed to sanitize
        mock_client.sanitize.assert_called_once_with(
            "Email john@example.com",
            entities=["EMAIL", "PHONE"],
        )

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_llm_type(self, mock_client_class):
        """Test that _llm_type includes 'privacy' prefix."""
        from langchain_ambientmeta import PrivacyLLM

        fake_llm = FakeLLM()

        wrapper = PrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
        )

        assert wrapper._llm_type == "privacy-fake"


    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_invoke_with_message_list(self, mock_client_class):
        """Test invoke with a list of BaseMessage objects."""
        from langchain_ambientmeta import PrivacyLLM

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Hello [PERSON_1]\nHow are you",
            session_id="ses_123",
        )
        mock_client.rehydrate.return_value = MagicMock(
            text="Hello John\nHow are you",
        )
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM(response="Hello [PERSON_1]")
        # Patch invoke to return a string
        object.__setattr__(fake_llm, "invoke", MagicMock(return_value="Hello [PERSON_1]"))

        wrapper = PrivacyLLM(llm=fake_llm, api_key="am_test_xxx")

        messages = [HumanMessage(content="Hello John"), HumanMessage(content="How are you")]
        result = wrapper.invoke(messages)

        # Verify messages were joined and sanitized
        mock_client.sanitize.assert_called_once()
        call_text = mock_client.sanitize.call_args[0][0]
        assert "Hello John" in call_text
        assert "How are you" in call_text

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_invoke_with_message_response(self, mock_client_class):
        """Test invoke when underlying LLM returns a BaseMessage."""
        from langchain_ambientmeta import PrivacyLLM

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1]",
            session_id="ses_123",
        )
        mock_client.rehydrate.return_value = MagicMock(
            text="I'll email john@example.com",
        )
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM()
        # Patch invoke to return an AIMessage
        object.__setattr__(
            fake_llm, "invoke",
            MagicMock(return_value=AIMessage(content="I'll email [EMAIL_1]")),
        )

        wrapper = PrivacyLLM(llm=fake_llm, api_key="am_test_xxx")
        result = wrapper.invoke("Email john@example.com")

        mock_client.rehydrate.assert_called_once()
        assert "john@example.com" in result

    @patch("langchain_ambientmeta.wrapper.AmbientMeta")
    def test_generate_multiple_prompts(self, mock_client_class):
        """Test _generate with multiple prompts."""
        from langchain_ambientmeta import PrivacyLLM

        mock_client = MagicMock()
        mock_client.sanitize.side_effect = [
            MagicMock(sanitized="Hello [PERSON_1]", session_id="ses_1"),
            MagicMock(sanitized="Call [PHONE_1]", session_id="ses_2"),
        ]
        mock_client.rehydrate.side_effect = [
            MagicMock(text="Hello John"),
            MagicMock(text="Call 555-0123"),
        ]
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM(response="response")

        wrapper = PrivacyLLM(llm=fake_llm, api_key="am_test_xxx")
        result = wrapper._generate(["Hello John", "Call 555-0123"])

        assert mock_client.sanitize.call_count == 2
        assert len(result.generations) == 2


class TestPrivacyCallbackHandler:
    """Tests for the PrivacyCallbackHandler."""

    @patch("langchain_ambientmeta.callback.AmbientMeta")
    def test_stats_tracking(self, mock_client_class):
        """Test that stats are tracked correctly."""
        from langchain_ambientmeta import PrivacyCallbackHandler
        from uuid import uuid4

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            entities_found=2,
            processing_ms=15,
            entities=[
                MagicMock(type="EMAIL", placeholder="[EMAIL_1]", confidence=0.99),
                MagicMock(type="PERSON", placeholder="[PERSON_1]", confidence=0.95),
            ],
        )
        mock_client_class.return_value = mock_client

        handler = PrivacyCallbackHandler(api_key="am_test_xxx", verbose=True)

        # Simulate LLM start callback
        handler.on_llm_start(
            serialized={},
            prompts=["Email john@example.com"],
            run_id=uuid4(),
        )

        stats = handler.stats
        assert stats["calls"] == 1
        assert stats["entities_found"] == 2
        assert stats["total_latency_ms"] == 15

    def test_reset_stats(self):
        """Test that stats can be reset."""
        from langchain_ambientmeta import PrivacyCallbackHandler

        with patch("langchain_ambientmeta.callback.AmbientMeta"):
            handler = PrivacyCallbackHandler(api_key="am_test_xxx")
            handler._calls = 10
            handler._entities_found = 25

            handler.reset_stats()

            assert handler.stats["calls"] == 0
            assert handler.stats["entities_found"] == 0

    @patch("langchain_ambientmeta.callback.AmbientMeta")
    def test_stats_tracked_without_verbose(self, mock_client_class):
        """Test that stats are tracked even when verbose=False."""
        from langchain_ambientmeta import PrivacyCallbackHandler
        from uuid import uuid4

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            entities_found=1,
            processing_ms=10,
            entities=[MagicMock(type="EMAIL", placeholder="[EMAIL_1]", confidence=0.99)],
        )
        mock_client_class.return_value = mock_client

        handler = PrivacyCallbackHandler(api_key="am_test_xxx", verbose=False)

        handler.on_llm_start(
            serialized={},
            prompts=["Email john@example.com"],
            run_id=uuid4(),
        )

        stats = handler.stats
        assert stats["calls"] == 1
        assert stats["entities_found"] == 1
        assert stats["total_latency_ms"] == 10

    @patch("langchain_ambientmeta.callback.AmbientMeta")
    def test_callback_no_entities(self, mock_client_class):
        """Test callback when no entities are detected."""
        from langchain_ambientmeta import PrivacyCallbackHandler
        from uuid import uuid4

        mock_client = MagicMock()
        mock_client.sanitize.return_value = MagicMock(
            entities_found=0,
            processing_ms=5,
            entities=[],
        )
        mock_client_class.return_value = mock_client

        handler = PrivacyCallbackHandler(api_key="am_test_xxx", verbose=True)

        handler.on_llm_start(
            serialized={},
            prompts=["Hello world"],
            run_id=uuid4(),
        )

        stats = handler.stats
        assert stats["calls"] == 1
        assert stats["entities_found"] == 0


class TestAsyncPrivacyLLM:
    """Tests for the async PrivacyLLM wrapper."""

    @pytest.mark.asyncio
    @patch("langchain_ambientmeta.wrapper.AsyncAmbientMeta")
    async def test_ainvoke(self, mock_client_class):
        """Test async invoke with sanitization."""
        from langchain_ambientmeta import AsyncPrivacyLLM

        # Mock the async client
        mock_client = AsyncMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1]",
            session_id="ses_123",
        )
        mock_client.rehydrate.return_value = MagicMock(
            text="Email john@example.com",
        )
        mock_client_class.return_value = mock_client

        # Use a real BaseLLM subclass
        fake_llm = FakeLLM(response="Email [EMAIL_1]")
        # Patch ainvoke to return async result (bypass Pydantic __setattr__)
        object.__setattr__(fake_llm, "ainvoke", AsyncMock(return_value="Email [EMAIL_1]"))

        wrapper = AsyncPrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
        )

        result = await wrapper.ainvoke("Email john@example.com")

        # Verify async methods were called
        mock_client.sanitize.assert_called_once()
        fake_llm.ainvoke.assert_called_once()
        mock_client.rehydrate.assert_called_once()

        assert "john@example.com" in result

    @pytest.mark.asyncio
    @patch("langchain_ambientmeta.wrapper.AsyncAmbientMeta")
    async def test_ainvoke_rehydrate_disabled(self, mock_client_class):
        """Test async invoke with auto_rehydrate=False."""
        from langchain_ambientmeta import AsyncPrivacyLLM

        mock_client = AsyncMock()
        mock_client.sanitize.return_value = MagicMock(
            sanitized="Email [EMAIL_1]",
            session_id="ses_123",
        )
        mock_client_class.return_value = mock_client

        fake_llm = FakeLLM(response="Email [EMAIL_1]")
        object.__setattr__(fake_llm, "ainvoke", AsyncMock(return_value="Email [EMAIL_1]"))

        wrapper = AsyncPrivacyLLM(
            llm=fake_llm,
            api_key="am_test_xxx",
            auto_rehydrate=False,
        )

        result = await wrapper.ainvoke("Email john@example.com")

        mock_client.sanitize.assert_called_once()
        mock_client.rehydrate.assert_not_called()
        assert "[EMAIL_1]" in result

    def test_async_generate_raises(self):
        """Test that sync _generate raises NotImplementedError."""
        from langchain_ambientmeta import AsyncPrivacyLLM

        fake_llm = FakeLLM()
        wrapper = AsyncPrivacyLLM(llm=fake_llm, api_key="am_test_xxx")

        with pytest.raises(NotImplementedError, match="sync operations"):
            wrapper._generate(["test"])
