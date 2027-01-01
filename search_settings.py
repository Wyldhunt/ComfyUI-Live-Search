"""
LiveSearch Settings Node
Handles search configuration separately from API and main logic
"""

import re
from datetime import date

DIRECT = "DuckDuckGo"
LEGACY_LENS = "SerpApi (Google Lens + DuckDuckGo Light)"
LIGHT = "SerpApi (DuckDuckGo Light)"
SERPAPI_ENGINES = {
    LIGHT: "duckduckgo_light",
    "SerpApi (DuckDuckGo)": "duckduckgo",
    "SerpApi (DuckDuckGo Images)": "duckduckgo_images",
}

IMAGE_ENGINE = "duckduckgo_images"
IMAGE_FILTERS = {
    "image_size": ("size", ["Small", "Medium", "Large", "Wallpaper"]),
    "image_color": ("color", ["color", "Monochrome", "Red", "Orange", "Yellow", "Green", "Blue",
                              "Purple", "Pink", "Brown", "Black", "Gray", "Teal", "White"]),
    "image_type": ("image_type", ["photo", "clipart", "gif", "transparent", "line"]),
    "image_layout": ("layout", ["Square", "Tall", "Wide"]),
    "image_license": ("license", ["Any", "Public", "Share", "ShareCommercially", "Modify", "ModifyCommercially"]),
}
DATES = {"Day": "d", "Week": "w", "Month": "m", "Year": "y"}
SAFE = {"Strict": "1", "Moderate": "-1", "Off": "-2"}


def _advanced(kind, default, tooltip, **extra):
    return kind, {"default": default, "advanced": True, "tooltip": tooltip, **extra}


SERP_INPUTS = {
    "serp_region": _advanced("STRING", "", "DuckDuckGo region (kl), e.g. us-en, uk-en, fr-fr or wt-wt."),
    "serp_safe": (["Default", *SAFE], {"default": "Default",
                  "tooltip": "Search and output policy for all backends. Strict = safe for work, Moderate/Default = "
                             "R-rated without hardcore, Off = lawful adult content allowed. Service filters vary."}),
    "serp_time": _advanced(["Any time", *DATES, "Custom"], "Any time", "DuckDuckGo date filter. Custom works with standard and Light."),
    "serp_date_range": _advanced("STRING", "", "When Custom is selected, use YYYY-MM-DD..YYYY-MM-DD."),
    "serp_start": _advanced("INT", 0, "Result offset for standard DuckDuckGo or Images. No automatic extra pages.",
                            min=0, max=10000),
    "serp_no_cache": _advanced("BOOLEAN", False, "Bypass SerpApi's cache when the agent runs. "
                              "ComfyUI can still reuse an unchanged result."),
    "serp_zero_trace": _advanced("BOOLEAN", False, "SerpApi Cloud/Enterprise only. Applies to searches, not the separate Lens upload."),
    **{name: _advanced(["Default", *choices], "Default",
                       "DuckDuckGo Images license filter. Any means all Creative Commons. Verify rights at the source."
                       if name == "image_license" else f"DuckDuckGo Images {param} filter, applied before download.")
       for name, (param, choices) in IMAGE_FILTERS.items()},
    "hide_ai_images": _advanced("BOOLEAN", False, "Ask DuckDuckGo Images to hide AI-generated images."),
    "lens_type": _advanced(["visual_matches", "exact_matches", "all"], "visual_matches", "TI2T Google Lens search type."),
    "lens_language": _advanced("STRING", "", "Google Lens language (hl), e.g. en, en-gb or es-419."),
    "lens_country": _advanced("STRING", "", "Google Lens country, e.g. us or de."),
    "lens_safe": _advanced(["Default", "active", "off"], "Default",
                           "Lens only. Default follows serp_safe. Active can tighten Lens filtering. "
                           "Off applies only when serp_safe is Off."),
    "lens_auto_crop": _advanced("BOOLEAN", False, "Let Google Lens crop the uploaded copy to a region of interest."),
}


def serp_options(settings, engine):
    """Allow only parameters documented for this specific search. No user-supplied URLs or keys."""
    if not engine:
        return {}
    params = {}
    for flag in ("no_cache", "zero_trace"):
        if settings.get("serp_" + flag):
            params[flag] = "true"
    if engine == "google_lens":
        for name, param, pattern in (("lens_language", "hl", r"[a-z]{2,3}(?:-(?:[a-z]{2}|[0-9]{3}))?"),
                                     ("lens_country", "country", r"[a-z]{2}")):
            code = settings.get(name, "").strip().lower()
            if code:
                if not re.fullmatch(pattern, code):
                    raise ValueError(f"Invalid {name} code in Live Search Settings.")
                params[param] = code
        if settings.get("lens_safe") == "active" or settings.get("serp_safe") == "Strict":
            params["safe"] = "active"
        elif settings.get("serp_safe") == "Off":
            params["safe"] = "off"
        if settings.get("lens_auto_crop"):
            params["auto_crop"] = "true"
        kind = settings.get("lens_type", "visual_matches")
        if kind not in ("visual_matches", "exact_matches", "all"):
            raise ValueError("Choose a supported lens_type in Live Search Settings.")
        if kind in ("all", "exact_matches"):
            params["type"] = kind
        # Only reviewed terms from the vision model may become q.
        return params

    region = settings.get("serp_region", "").strip().lower()
    if region:
        if not re.fullmatch(r"[a-z]{2}-[a-z]{2,3}", region):
            raise ValueError("Use a DuckDuckGo region code such as us-en in serp_region.")
        params["kl"] = region
    when = settings.get("serp_time")
    if when in DATES:
        params["df"] = DATES[when]
    elif when == "Custom":
        if engine == IMAGE_ENGINE:
            raise ValueError("DuckDuckGo Images supports Day, Week, Month, Year or Any time.")
        span = settings.get("serp_date_range", "").strip()
        try:
            if not re.fullmatch(r"\d{4}-\d\d-\d\d\.\.\d{4}-\d\d-\d\d", span):
                raise ValueError
            first, last = map(date.fromisoformat, span.split(".."))
            if first > last:
                raise ValueError
        except ValueError:
            raise ValueError("Use a valid ascending YYYY-MM-DD..YYYY-MM-DD range in serp_date_range.") from None
        params["df"] = span
    if engine in ("duckduckgo", IMAGE_ENGINE):
        if settings.get("serp_safe") in SAFE:
            params["safe"] = SAFE[settings["serp_safe"]]
        if settings.get("serp_start"):
            params["start"] = settings["serp_start"]
    if engine == IMAGE_ENGINE:
        for name, (param, choices) in IMAGE_FILTERS.items():
            if settings.get(name) in choices:
                params[param] = settings[name]
        if settings.get("hide_ai_images"):
            params["hide_ai_images"] = "true"
    return params


def text_backend(value):
    # Old workflows encoded both stages in the backend selector.
    if value == LEGACY_LENS:
        return LIGHT
    if not isinstance(value, str) or (value != DIRECT and value not in SERPAPI_ENGINES):
        raise ValueError("Choose a supported search backend in Live Search Settings.")
    return value


class LiveSearch_Settings:
    """
    Search Settings Node
    Configures search behavior and optimization options
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["T2T", "TI2T"], {
                    "default": "T2T",
                    "tooltip": "With web search ON, the TI2T model sees the entire batch and chooses one "
                               "image to upload to SerpApi for Google Lens. Requires SERPAPI_API_KEY.",
                }),
                "enable_web_search": ("BOOLEAN", {"default": True, "label_on": "Web ON (TI2T uploads to Lens)",
                                                  "label_off": "Web Search OFF"}),
                "num_results": ("INT", {"default": 3, "min": 1, "max": 10, "step": 1,
                                       "tooltip": "Maximum Lens matches and web pages per search. Also used when image_candidates is 0."}),
                "output_language": (["中文", "English"], {"default": "中文"}),
                "optimize_query": ("BOOLEAN", {"default": True, "label_on": "Query Optimization ON",
                                              "label_off": "Query Optimization OFF",
                                              "tooltip": "Controls T2T. Online TI2T always generates a query after Lens."}),
            },
            "optional": {
                "proxy": ("STRING", {"default": "", "placeholder": "http://127.0.0.1:7890 (Optional)"}),
                "search_backend": ("COMBO", {
                    "options": [DIRECT, *SERPAPI_ENGINES],
                    "default": DIRECT,
                    "tooltip": "Online TI2T uses Lens first. Each SerpApi search may use a credit. "
                               "DuckDuckGo Images downloads candidates and sends previews to the "
                               "TI2T vision model for selection in either mode.",
                }),
                "image_candidates": ("INT", {"default": 0, "min": 0, "max": 12,
                                             "tooltip": "Images to evaluate. 0 follows num_results. More previews use more context."}),
                "max_output_images": ("INT", {"default": 3, "min": 1, "max": 10,
                                              "tooltip": "Maximum search images to return. Input images do not count toward this limit."}),
                "image_megapixels": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01,
                                               "tooltip": "Target per image, using the first selection's aspect ratio. 0 keeps legacy sizing."}),
                "image_fit": (["pad", "center crop"], {"default": "pad",
                              "tooltip": "Fit later images to the first. Pad keeps the entire photo. Center crop fills the frame."}),
                **SERP_INPUTS,
                # Append new widgets after existing ones to preserve positional workflows.
                "pass_through_images": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Append all input images after the selected search images, using image_fit "
                               "to match their size. With no selections, pass through the original batch. "
                               "Requires a provider and mode that review every input image.",
                }),
            }
        }

    RETURN_TYPES = ("SEARCH_SETTINGS",)
    RETURN_NAMES = ("search_settings",)
    FUNCTION = "load_settings"
    CATEGORY = "LiveSearch"

    @classmethod
    def VALIDATE_INPUTS(cls, search_backend=DIRECT):
        if search_backend is None:
            # A connected value is available only when load_settings executes.
            return True
        # Accept the retired combined value in saved API prompts without advertising it.
        try:
            text_backend(search_backend)
        except ValueError as exc:
            return str(exc)
        return True

    def load_settings(self, mode, enable_web_search, num_results, output_language, optimize_query,
                      proxy="", search_backend=DIRECT, image_candidates=0, max_output_images=3,
                      image_megapixels=1.0, image_fit="pad", pass_through_images=False, **filters):
        """
        Load search settings
        Returns a settings dict that can be passed to the search agent
        """
        normalized_mode = mode if mode in ("T2T", "TI2T") else "T2T"

        search_settings = {
            "mode": normalized_mode,
            "enable_web_search": enable_web_search,
            "num_results": num_results,
            "output_language": output_language,
            "optimize_query": optimize_query,
            "proxy": proxy.strip() if proxy else None,
            "search_backend": text_backend(search_backend),
            "image_candidates": image_candidates,
            "max_output_images": max_output_images,
            "image_megapixels": image_megapixels,
            "image_fit": image_fit,
            "pass_through_images": pass_through_images,
            **{key: value for key, value in filters.items() if key in SERP_INPUTS},
        }

        return (search_settings,)

NODE_CLASS_MAPPINGS = {
    "LiveSearch_Settings": LiveSearch_Settings
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LiveSearch_Settings": "⚙️ Live Search Settings"
}

