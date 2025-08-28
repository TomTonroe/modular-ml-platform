"""Simple LLM client for basic text tasks."""

from __future__ import annotations
import requests
from typing import Any, Dict, Optional
from core.config.settings import get_settings


class LLMClient:
    def __init__(self):
        self.settings = get_settings()
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.default_model = "openai/gpt-oss-20b:free"

    def call(self, task: str, prompt: str, model: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Call LLM with specified task and prompt."""
        if self.settings.llm_provider == "mock":
            return {"task": task, "output": f"[MOCK:{task}] {prompt[:60]}..."}

        elif self.settings.llm_provider == "openrouter":
            return self._call_openrouter(task, prompt, model, **kwargs)

        else:
            return {
                "task": task,
                "output": f"[ERROR] Unknown provider: {self.settings.llm_provider}",
            }

    def _call_openrouter(
        self, task: str, prompt: str, model: Optional[str] = None, **kwargs
    ) -> Dict[str, Any]:
        """Call OpenRouter API."""
        if not self.settings.openrouter_api_key:
            return {"task": task, "output": "[ERROR] OpenRouter API key not configured"}

        model_name = model or self.default_model
        messages = self._create_messages(task, prompt)

        try:
            headers = {
                "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                "Content-Type": "application/json",
            }

            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 500),
            }

            response = requests.post(self.base_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()

            result = response.json()
            content = result["choices"][0]["message"]["content"]
            return {"task": task, "output": content, "model": model_name}

        except requests.RequestException as e:
            return {"task": task, "output": f"[ERROR] Request failed: {str(e)}"}
        except (KeyError, IndexError) as e:
            return {"task": task, "output": f"[ERROR] Invalid response format: {str(e)}"}

    def _create_messages(self, task: str, prompt: str) -> list[Dict[str, str]]:
        """Create messages for different task types."""
        task_prompts = {
            "summarize": "You are a helpful assistant that creates concise summaries.",
            "analyze": "You are a data analyst that provides clear insights.",
            "chat": "You are a helpful AI assistant.",
        }

        system_msg = task_prompts.get(task, "You are a helpful AI assistant.")
        user_msg = f"Please {task} the following:\n\n{prompt}" if task in task_prompts else prompt

        return [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]

    def list_available_tasks(self) -> list[str]:
        """List available tasks for the UI."""
        return ["summarize", "analyze", "chat"]


llm_client = LLMClient()
