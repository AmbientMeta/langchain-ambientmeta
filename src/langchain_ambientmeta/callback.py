"""LangChain callback handler for privacy-aware logging.

This callback handler can be used to track PII sanitization events
in LangChain chains and agents.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from ambientmeta import AmbientMeta


class PrivacyCallbackHandler(BaseCallbackHandler):
    """Callback handler that tracks privacy sanitization in LangChain.

    This handler logs sanitization events and can be used to monitor
    PII detection across chain executions.

    Example:
        from langchain_ambientmeta import PrivacyCallbackHandler

        handler = PrivacyCallbackHandler(api_key="am_live_xxx")
        llm = ChatOpenAI(callbacks=[handler])

        # Use with chains
        chain = prompt | llm
        chain.invoke({"input": "Email john@example.com"}, config={"callbacks": [handler]})

        # Check stats
        print(handler.stats)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.ambientmeta.com",
        entities: Optional[List[str]] = None,
        verbose: bool = False,
    ):
        """Initialize the callback handler.

        Args:
            api_key: AmbientMeta API key
            base_url: AmbientMeta API base URL
            entities: Entity types to detect (None means all)
            verbose: Whether to print sanitization events
        """
        self.api_key = api_key
        self.base_url = base_url
        self.entities = entities
        self.verbose = verbose
        self._client = AmbientMeta(api_key=api_key, base_url=base_url)

        # Stats tracking
        self._calls = 0
        self._entities_found = 0
        self._total_latency_ms = 0

    @property
    def stats(self) -> Dict[str, Any]:
        """Get sanitization statistics."""
        return {
            "calls": self._calls,
            "entities_found": self._entities_found,
            "total_latency_ms": self._total_latency_ms,
            "avg_latency_ms": (
                self._total_latency_ms / self._calls if self._calls > 0 else 0
            ),
        }

    def reset_stats(self) -> None:
        """Reset statistics counters."""
        self._calls = 0
        self._entities_found = 0
        self._total_latency_ms = 0

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Log when LLM starts processing prompts."""
        for prompt in prompts:
            result = self._client.sanitize(prompt, entities=self.entities)
            self._calls += 1
            self._entities_found += result.entities_found
            self._total_latency_ms += result.processing_ms

            if self.verbose and result.entities_found > 0:
                print(f"[Privacy] Detected {result.entities_found} entities:")
                for entity in result.entities:
                    print(f"  - {entity.type}: {entity.placeholder} (conf: {entity.confidence:.2f})")

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Log when LLM completes."""
        if self.verbose:
            print(
                f"[Privacy] LLM completed. "
                f"Total entities found: {self._entities_found}"
            )

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Log when a chain starts."""
        if self.verbose:
            chain_name = serialized.get("name", "unknown")
            print(f"[Privacy] Chain '{chain_name}' started")

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Log when a chain completes."""
        if self.verbose:
            print(f"[Privacy] Chain completed. Stats: {self.stats}")
