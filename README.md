# langchain-ambientmeta

[![PyPI](https://img.shields.io/pypi/v/langchain-ambientmeta)](https://pypi.org/project/langchain-ambientmeta/)
[![CI](https://github.com/AmbientMeta/langchain-ambientmeta/actions/workflows/ci.yml/badge.svg)](https://github.com/AmbientMeta/langchain-ambientmeta/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/AmbientMeta/langchain-ambientmeta/blob/main/LICENSE)

PII protection for LangChain workflows. Sanitize sensitive data before it reaches your LLM. Restore originals after. The LLM never sees real data.

## Installation

```bash
pip install langchain-ambientmeta
```

## Quick Start

```python
from langchain_ambientmeta import PrivacyLLM
from langchain_openai import ChatOpenAI

# Wrap any LangChain LLM
llm = PrivacyLLM(
    llm=ChatOpenAI(model="gpt-4"),
    api_key="am_live_xxx",  # Get your key at ambientmeta.com
)

# PII is automatically sanitized before the LLM call
# and restored in the response
response = llm.invoke("Email john@example.com about the meeting")
# The LLM never sees the actual email address
```

## How It Works

```
Input: "Email john@acme.com about the merger"
     ↓ (sanitize)
LLM sees: "Email [EMAIL_1] about the merger"
     ↓ (LLM responds)
LLM output: "I'll contact [EMAIL_1] tomorrow"
     ↓ (rehydrate)
Output: "I'll contact john@acme.com tomorrow"
```

1. Your input is sent to the AmbientMeta Privacy Gateway
2. PII is detected and replaced with safe placeholders
3. The sanitized text is sent to your LLM
4. The LLM response is rehydrated with the original values
5. You get a natural response without ever exposing PII to the LLM

## Features

### Sync and Async Support

```python
from langchain_ambientmeta import PrivacyLLM, AsyncPrivacyLLM

# Synchronous
llm = PrivacyLLM(llm=ChatOpenAI(), api_key="am_xxx")
response = llm.invoke("Contact john@example.com")

# Asynchronous
async_llm = AsyncPrivacyLLM(llm=ChatOpenAI(), api_key="am_xxx")
response = await async_llm.ainvoke("Contact john@example.com")
```

### Custom Entity Types

```python
llm = PrivacyLLM(
    llm=ChatOpenAI(),
    api_key="am_xxx",
    entities=["EMAIL", "PHONE", "SSN"],  # Only detect these types
)
```

### Disable Auto-Rehydration

For cases where you want to keep placeholders in the output:

```python
llm = PrivacyLLM(
    llm=ChatOpenAI(),
    api_key="am_xxx",
    auto_rehydrate=False,
)

response = llm.invoke("Email john@example.com")
# Response: "I'll contact [EMAIL_1] tomorrow"
```

### Monitoring with PrivacyCallbackHandler

`PrivacyCallbackHandler` tracks PII detection statistics across your chain executions. It is a **monitoring tool** — it does not sanitize prompts. Use `PrivacyLLM` or `AsyncPrivacyLLM` for actual PII protection.

```python
from langchain_ambientmeta import PrivacyCallbackHandler

handler = PrivacyCallbackHandler(api_key="am_xxx", verbose=True)

# Use with any LangChain chain
chain = prompt | llm
chain.invoke({"input": "..."}, config={"callbacks": [handler]})

# Check stats
print(handler.stats)
# {'calls': 5, 'entities_found': 12, 'avg_latency_ms': 8.5}
```

Stats are always tracked. Set `verbose=True` to also print detection details to stdout.

## Supported Entity Types

See the [full entity type reference](https://docs.ambientmeta.com/api-reference) for the complete list. Common types include:

`PERSON`, `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `LOCATION`, `ORGANIZATION`, `ADDRESS`, `DOB`, `IP_ADDRESS`, `URL`, `REFERENCE_ID`

## Use with LangChain Chains

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_ambientmeta import PrivacyLLM
from langchain_openai import ChatOpenAI

llm = PrivacyLLM(
    llm=ChatOpenAI(model="gpt-4"),
    api_key="am_xxx",
)

prompt = ChatPromptTemplate.from_template("Summarize this email: {email}")
chain = prompt | llm

response = chain.invoke({
    "email": "Hi John, please send the contract to sarah@acme.com..."
})
```

## Documentation

- [Full Documentation](https://docs.ambientmeta.com/guides/langchain)
- [API Reference](https://docs.ambientmeta.com/api-reference)
- [AmbientMeta](https://ambientmeta.com)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

MIT — see [LICENSE](LICENSE) for details.
