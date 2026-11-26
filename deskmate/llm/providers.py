"""One small interface over several LLM backends.

Every provider exposes exactly two methods:

    chat(messages)  -> str                 # messages = [{"role": "system"|"user"|"assistant", "content": str}]
    embed(texts)    -> list[list[float]]   # one vector per input text

The rest of the app only talks to this interface, so switching from a local
open-source model to Azure AI Foundry or Amazon Bedrock is one env var:
LLM_PROVIDER=ollama | azure | bedrock | hf | mock
"""

from __future__ import annotations

import json
import os
import re

import requests

from deskmate.llm.embeddings import HashEmbedder

REFUSAL = "I'm not sure — I'll raise a ticket"


class LLMProvider:
    """Base class. Subclasses fill in chat() and embed()."""

    name = "base"
    model = ""

    def chat(self, messages: list[dict]) -> str:  # pragma: no cover - interface only
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        raise NotImplementedError


# -----------------------------------------------------------------------------
# Azure AI Foundry / Azure OpenAI
# -----------------------------------------------------------------------------
class AzureFoundryProvider(LLMProvider):
    """Chat + embeddings through a model deployment in Azure AI Foundry (Azure OpenAI API).

    Env vars: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT,
              AZURE_OPENAI_API_VERSION, AZURE_OPENAI_EMBED_DEPLOYMENT (optional).
    """

    name = "azure"

    def __init__(self):
        from openai import AzureOpenAI  # imported here so other providers don't need it

        self.model = os.environ["AZURE_OPENAI_DEPLOYMENT"]
        self.embed_model = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small")
        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )

    def chat(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,  # in Azure this is the *deployment* name
            messages=messages,
            temperature=0,  # deterministic answers for support + evaluation
            max_tokens=600,
        )
        return response.choices[0].message.content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.embed_model, input=texts)
        return [item.embedding for item in response.data]


# -----------------------------------------------------------------------------
# Amazon Bedrock
# -----------------------------------------------------------------------------
class BedrockProvider(LLMProvider):
    """Chat through the Bedrock Runtime Converse API; embeddings via Titan.

    Env vars: AWS_REGION, BEDROCK_MODEL_ID, BEDROCK_EMBED_MODEL_ID, plus the usual
    AWS credentials (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY or an AWS profile).
    """

    name = "bedrock"

    def __init__(self):
        import boto3

        self.model = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
        self.embed_model = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
        self.client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))

    @staticmethod
    def to_converse(messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """Convert OpenAI-style messages to Converse format.

        Converse takes the system prompt separately and requires user/assistant
        turns to alternate, so consecutive same-role messages are merged.
        """
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        turns: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if turns and turns[-1]["role"] == m["role"]:
                turns[-1]["content"][0]["text"] += "\n\n" + m["content"]
            else:
                turns.append({"role": m["role"], "content": [{"text": m["content"]}]})
        return system, turns

    def chat(self, messages: list[dict]) -> str:
        system, turns = self.to_converse(messages)
        response = self.client.converse(
            modelId=self.model,
            messages=turns,
            system=system,
            inferenceConfig={"temperature": 0, "maxTokens": 600},
        )
        return response["output"]["message"]["content"][0]["text"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:  # Titan embeds one text per call
            response = self.client.invoke_model(modelId=self.embed_model, body=json.dumps({"inputText": text}))
            vectors.append(json.loads(response["body"].read())["embedding"])
        return vectors


# -----------------------------------------------------------------------------
# Ollama (local open-source models, default)
# -----------------------------------------------------------------------------
class OllamaProvider(LLMProvider):
    """Talks to a local Ollama server over its REST API.

    Env vars: OLLAMA_HOST (default http://localhost:11434), OLLAMA_MODEL, OLLAMA_EMBED_MODEL.
    """

    name = "ollama"

    def __init__(self):
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    def chat(self, messages: list[dict]) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": 0}}
        response = requests.post(f"{self.host}/api/chat", json=payload, timeout=300)
        response.raise_for_status()
        return response.json()["message"]["content"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(f"{self.host}/api/embed", json={"model": self.embed_model, "input": texts}, timeout=300)
        response.raise_for_status()
        return response.json()["embeddings"]


# -----------------------------------------------------------------------------
# Hugging Face transformers (local open-source model, no server needed)
# -----------------------------------------------------------------------------
class HFLocalProvider(LLMProvider):
    """Runs a small open-weights instruct model (default Qwen2.5-0.5B-Instruct) in-process on CPU.

    Useful when Ollama isn't installed. Env vars: HF_MODEL, HF_MAX_NEW_TOKENS, HF_DTYPE.
    bfloat16 halves memory (~1 GB for 0.5B params) at a small speed cost on CPU.
    """

    name = "hf"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.max_new_tokens = int(os.getenv("HF_MAX_NEW_TOKENS", "256"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        dtype = getattr(torch, os.getenv("HF_DTYPE", "bfloat16"))
        self.lm = AutoModelForCausalLM.from_pretrained(self.model, dtype=dtype)
        self.lm.eval()

    def chat(self, messages: list[dict]) -> str:
        # The chat template turns role/content messages into the exact token format the model was trained on.
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.no_grad():
            output = self.lm.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]  # drop the prompt tokens
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Use EMBED_PROVIDER=local (sentence-transformers) with the hf provider")


# -----------------------------------------------------------------------------
# Mock (tests / CI / offline demo)
# -----------------------------------------------------------------------------
class MockProvider(LLMProvider):
    """No network, no model. Produces deterministic output by recognising which prompt it got.

    - ticket prompt     -> valid SupportTicket JSON
    - condense prompt   -> returns the follow-up question unchanged
    - judge prompt      -> fixed rubric JSON
    - answer prompt     -> first sentences of source [1] with a citation (an extractive baseline)
    """

    name = "mock"
    model = "mock-extractive"

    def chat(self, messages: list[dict]) -> str:
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if "SupportTicket" in system:
            return self._ticket(messages)
        if "standalone question" in system:
            match = re.search(r"Follow-up question:\s*(.+)", last, re.S)
            return (match.group(1) if match else last).strip()
        if "You are grading" in system:
            return json.dumps({"correctness": 3, "groundedness": 3, "reason": "mock judge"})
        return self._extractive_answer(last)

    def _extractive_answer(self, user_message: str) -> str:
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\[2\]|\nQuestion:)", user_message, re.S)
        if not match:
            return REFUSAL + "."
        # Skip the "[Product] Title" line, keep the first ~2 sentences.
        body = " ".join(match.group(1).split("\n")[1:]) or match.group(1)
        sentences = re.split(r"(?<=[.!?])\s+", body.strip())
        return " ".join(sentences[:3]).strip() + " [1]"

    def _ticket(self, messages: list[dict]) -> str:
        convo = " ".join(m["content"] for m in messages[1:]).lower()
        product = next((p for p in ("Outlook", "Teams", "OneDrive", "SharePoint") if p.lower() in convo), "Other")
        user_lines = [m["content"] for m in messages[1:] if m["role"] == "user"]
        summary = (user_lines[-1] if user_lines else "User needs help")[:150]
        return json.dumps(
            {
                "product": product,
                "category": "other",
                "severity": "medium",
                "summary": summary,
                "steps_tried": ["Asked DeskMate"],
            }
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts).tolist()


PROVIDERS = {
    "azure": AzureFoundryProvider,
    "bedrock": BedrockProvider,
    "ollama": OllamaProvider,
    "hf": HFLocalProvider,
    "mock": MockProvider,
}


def get_provider(name: str | None = None) -> LLMProvider:
    """Factory: build the provider named by `name` or the LLM_PROVIDER env var."""
    key = (name or os.getenv("LLM_PROVIDER", "ollama")).lower()
    if key not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER '{key}'. Choose from {sorted(PROVIDERS)}")
    return PROVIDERS[key]()
