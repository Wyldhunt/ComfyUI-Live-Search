"""Shared text and vision requests for the chat and research nodes."""

import base64
import io
import json
import logging
import re

import requests
from PIL import Image

from .api_loader import OLLAMA, ollama_think
from .image_results import input_batches

logger = logging.getLogger(__name__)


def selected_model(model_config, mode):
    model = model_config.get("ti2t_model" if mode == "TI2T" else "t2t_model")
    if not model or model in ("No VLM models available", "No T2T models available"):
        raise ValueError(f"Select a {mode} model in Live Search API Loader.")
    return model


def build_messages(system, text, images):
    content = text
    if images:
        content = [{"type": "text", "text": text}]
        content.extend({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
                       for data in images)
    messages = [{"role": "user", "content": content}]
    if system.strip():
        messages.insert(0, {"role": "system", "content": system})
    return messages


def encode_images(image, batch):
    images = []
    for tensor in input_batches(image):
        for frame in tensor:
            frame = frame.detach().cpu()
            array = frame.clamp(0, 1).mul(255).byte().numpy()
            if array.shape[-1] == 1:
                array = array[..., 0]
            with io.BytesIO() as buf:
                Image.fromarray(array).save(buf, format="PNG")
                images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            if not batch:
                return images
    if not images:
        raise ValueError("The connected image batch is empty.")
    return images


class ModelRequestError(RuntimeError):
    """The provider failed to produce a usable answer."""


class LLMClient:
    RESPONSES_MODEL_PREFIXES = ("gpt-5",)

    @staticmethod
    def _ollama_answer(message):
        # A few custom templates put the opening marker in the prompt. With
        # think=false their content may still start with notes and a lone closing tag.
        content = (message.get("content") or "").strip()
        if re.match(r"<think>", content, re.I):
            parts = re.split(r"</think>", content, maxsplit=1, flags=re.I)
            if len(parts) < 2:
                raise ModelRequestError("Error: Ollama stopped before the answer. Check max_tokens and thinking settings.")
            content = parts[1].strip()
        elif not message.get("thinking") and not content.startswith(("{", "[", "```")):
            parts = re.split(r"(?im)(?:^[ \t]*|(?<=[.!?。！？]))</think>", content, maxsplit=1)
            if len(parts) == 2:
                content = parts[1].strip()
        if not content:
            raise ModelRequestError("Error: Empty Ollama answer. Check model and max_tokens.")
        return content

    @staticmethod
    def configuration_error(config):
        provider = config.get("provider", "")
        if provider not in (OLLAMA, "Custom") and not (config.get("api_key") or "").strip():
            return "Error: API Key is missing."
        return ""

    @staticmethod
    def _should_use_responses_api(provider, model):
        if provider != "OpenAI":
            return False
        return model.startswith(LLMClient.RESPONSES_MODEL_PREFIXES)

    @staticmethod
    def _messages_to_responses_input(messages):
        """
        Convert Chat Completions style messages to Responses API format
        """
        responses_input = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            parts = []
            if isinstance(content, str):
                if content:
                    parts.append({"type": "input_text", "text": content})
            elif isinstance(content, list):
                for item in content:
                    item_type = item.get("type")
                    if item_type in ("text", "input_text"):
                        parts.append({"type": "input_text", "text": item.get("text", "")})
                    elif item_type == "image_url":
                        image_meta = item.get("image_url", {})
                        input_image = {"type": "input_image"}
                        if "url" in image_meta:
                            input_image["image_url"] = image_meta["url"]
                        if "detail" in image_meta:
                            input_image["detail"] = image_meta["detail"]
                        parts.append(input_image)
                    elif item_type == "input_image":
                        parts.append(item)
                    else:
                        if isinstance(item, dict):
                            parts.append({"type": "input_text", "text": item.get("text", json.dumps(item, ensure_ascii=False))})
                        else:
                            parts.append({"type": "input_text", "text": str(item)})
            else:
                parts.append({"type": "input_text", "text": str(content)})

            if not parts:
                parts.append({"type": "input_text", "text": ""})

            responses_input.append({
                "role": role,
                "content": parts
            })
        return responses_input

    @staticmethod
    def _ollama_messages(messages):
        converted = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                converted.append(message)
                continue
            text = "\n".join(part["text"] for part in content if part["type"] == "text")
            images = [part["image_url"]["url"].split(",", 1)[1]
                      for part in content if part["type"] == "image_url"]
            converted.append({"role": message["role"], "content": text, "images": images})
        return converted

    @staticmethod
    def chat_completion(model_config, messages):
        """The research pipeline handles failed calls as text, including partial results."""
        try:
            return LLMClient.request(model_config, messages)
        except ModelRequestError as exc:
            return str(exc)

    @staticmethod
    def request(model_config, messages):
        """
        Generic OpenAI-compatible chat completion using config from API Loader
        Supports both T2T (LLM) and TI2T (VLM) models
        """
        api_key = model_config.get("api_key", "")
        base_url = model_config.get("base_url", "")
        model = model_config.get("model", "")
        temperature = model_config.get("temperature", 0.7)
        max_tokens = model_config.get("max_tokens", 2048)
        timeout = model_config.get("timeout", 120)
        proxy = model_config.get("proxy", None)
        provider = model_config.get("provider", "")

        error = LLMClient.configuration_error(model_config)
        if error:
            raise ModelRequestError(error)

        use_responses_api = LLMClient._should_use_responses_api(provider, model)

        # Anthropic (Claude) uses /messages endpoint instead of /chat/completions
        if provider == OLLAMA:
            url = f"{base_url.rstrip('/')}/api/chat"
        elif "Anthropic" in provider:
            url = f"{base_url.rstrip('/')}/messages"
        elif use_responses_api:
            url = f"{base_url.rstrip('/')}/responses"
        else:
            url = f"{base_url.rstrip('/')}/chat/completions"

        # Provider-specific authentication and headers
        headers = {
            "Content-Type": "application/json"
        }

        # Anthropic (Claude) uses x-api-key header instead of Bearer token
        if "Anthropic" in provider:
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"  # Latest stable version
        elif api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # Anthropic (Claude) uses different payload structure
        if provider == OLLAMA:
            payload = {
                "model": model, "stream": False,
                "messages": LLMClient._ollama_messages(messages),
                "options": {**model_config.get("ollama_options", {}),
                            "temperature": temperature, "num_predict": max_tokens},
            }
            think = ollama_think(model_config, model_config.get("model_slot", "T2T"))
            if think is not None:
                payload["think"] = think
            if "keep_alive" in model_config:
                payload["keep_alive"] = model_config["keep_alive"]
            if model_config.get("response_schema"):
                payload["format"] = model_config["response_schema"]
        elif "Anthropic" in provider:
            blocks = []
            systems = []
            for message in messages:
                content = message["content"]
                if message["role"] == "system":
                    systems.append(content)
                    continue
                if isinstance(content, list):
                    converted = []
                    for part in content:
                        if part["type"] == "image_url":
                            meta, encoded = part["image_url"]["url"].split(",", 1)
                            part = {"type": "image", "source": {"type": "base64",
                                    "media_type": meta[5:].split(";")[0], "data": encoded}}
                        converted.append(part)
                    content = converted
                blocks.append({**message, "content": content})
            payload = {"model": model, "max_tokens": max_tokens, "messages": blocks}
            # With anthropic-version 2023-06-01, Claude models through 4.6
            # accept temperature. Later versions reject non-default values.
            if re.match(r"^claude-(?:[123]-|(?:sonnet|haiku|opus)-4(?:-[0-6])?(?:-\d{8})?$)", model):
                payload["temperature"] = min(temperature, 1.0)
            if systems:
                payload["system"] = "\n".join(systems)
        elif use_responses_api:
            payload = {
                "model": model,
                "input": LLMClient._messages_to_responses_input(messages)
            }
            if max_tokens:
                payload["max_output_tokens"] = max_tokens
        else:
            # Standard OpenAI-compatible format
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False # Explicitly disable stream as requested
            }
            if provider == "OpenAI" and model.startswith(("o1", "o3", "o4")):
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                payload.pop("temperature")

        proxies = {"http": proxy, "https": proxy} if proxy else None
        try:
            with requests.Session() as session:
                if provider == OLLAMA:
                    session.trust_env = False
                    proxies = None
                response = session.post(url, headers=headers, json=payload, timeout=timeout,
                                        proxies=proxies, allow_redirects=False)
            if response.status_code != 200:
                try:
                    detail = response.json().get("error", "")
                    if isinstance(detail, dict):
                        detail = detail.get("message", "")
                except (ValueError, AttributeError):
                    detail = ""
                detail = str(detail).replace(api_key, "***") if api_key else str(detail)
                raise ModelRequestError(f"Error calling {provider}: HTTP {response.status_code} - {detail[:400]}")
            data = response.json()

            if provider == OLLAMA:
                logger.debug("Ollama tokens per call: input=%s generated=%s",
                             data.get("prompt_eval_count"), data.get("eval_count"))
                if data.get("done_reason") == "length":
                    logger.warning("Ollama reached a generation limit. Check max_tokens and model context.")
                return LLMClient._ollama_answer(data.get("message", {}))

            # Anthropic (Claude) uses different response format
            if "Anthropic" in provider:
                if 'content' in data and len(data['content']) > 0:
                    # Claude returns content as array of text blocks
                    content_blocks = data['content']
                    text_content = ""
                    for block in content_blocks:
                        if block.get('type') == 'text':
                            text_content += block.get('text', '')
                    if not text_content.strip():
                        raise ModelRequestError("Error: Empty Anthropic answer.")
                    return text_content
                else:
                    raise ModelRequestError("Error: Unexpected response format from Anthropic.")
            elif use_responses_api:
                # Responses API returns output_text plus structured output array
                output_text = data.get("output_text")
                if isinstance(output_text, str) and output_text.strip():
                    return output_text.strip()
                if isinstance(output_text, list) and any(t.strip() for t in output_text):
                    return "\n".join(output_text).strip()
                output_items = data.get("output", [])
                collected_text = []
                for item in output_items:
                    if item.get("type") == "message":
                        for content in item.get("content", []):
                            if content.get("type") in ("output_text", "text", "input_text"):
                                collected_text.append(content.get("text", ""))
                    elif item.get("type") in ("output_text", "text"):
                        collected_text.append(item.get("text", ""))
                if any(t.strip() for t in collected_text):
                    return "\n".join(collected_text).strip()
                raise ModelRequestError("Error: No text in Responses API output.")
            # Standard OpenAI-compatible format (OpenAI, DeepSeek, Grok, Volcengine, Gemini, Aliyun, Ollama)
            elif 'choices' in data and len(data['choices']) > 0:
                content = data["choices"][0]["message"].get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                raise ModelRequestError("Error: Empty model answer. Check the model and increase max_tokens.")
            else:
                raise ModelRequestError("Error: Unexpected response format from LLM provider.")

        except ModelRequestError:
            raise
        except Exception as e:
            raise ModelRequestError(
                f"Error calling {provider} ({type(e).__name__}). Check model, base URL and timeout."
            ) from None
