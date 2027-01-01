"""Single-turn chat with the model configured by Live Search API Loader."""

from .api_loader import OLLAMA, check_ollama_model
from .llm_client import LLMClient, build_messages, encode_images, selected_model


class LiveSearch_Chat:
    CATEGORY = "LiveSearch"
    DESCRIPTION = ("Send one prompt and an optional image batch directly to the configured model. "
                   "No web searches, research instructions or saved chat history.")
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("reply",)
    FUNCTION = "chat"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_config": ("MODEL_CONFIG",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": False,
                                      "placeholder": "What would you like to ask?"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Connect an image or batch to use the loader's vision model. "
                                               "All images are sent together in input order."}),
                "system_message": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False,
                                              "placeholder": "Optional instructions for the model"}),
            },
        }

    def chat(self, model_config, prompt, image=None, system_message=""):
        if image is None and not prompt.strip():
            raise ValueError("Enter a prompt or connect an image to Live Search Chat.")
        mode = "TI2T" if image is not None else "T2T"
        config = dict(model_config, model=selected_model(model_config, mode), model_slot=mode)
        error = LLMClient.configuration_error(config)
        if error:
            raise ValueError(error)
        if config.get("provider") == OLLAMA:
            check_ollama_model(config, mode, has_images=image is not None)
        images = encode_images(image, batch=True) if image is not None else []
        messages = build_messages(system_message, prompt, images)
        return (LLMClient.request(config, messages),)
