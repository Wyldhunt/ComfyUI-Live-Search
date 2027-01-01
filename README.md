# ComfyUI Live Search

[中文文档](README_CN.md) · [Original project](https://github.com/Zone-Roam/ComfyUI-Live-Search) · [Fork on GitHub](https://github.com/Wyldhunt/ComfyUI-Live-Search) · [Apache 2.0](LICENSE)

Ask a question, connect an image batch, or do both. Live Search can answer using a local Ollama model, look up current information on the web, or choose a photo from the batch for a reverse image search. The agent returns an answer, source links and the text search query. DuckDuckGo Images can also return a batch of photos chosen by a vision model.

## About this fork

[Zone-Roam](https://github.com/Zone-Roam) created [ComfyUI-Live-Search](https://github.com/Zone-Roam/ComfyUI-Live-Search) and released it under the [Apache License 2.0](LICENSE). Thank you for building the original three-node workflow and sharing it with the community.

[Wyldhunt](https://github.com/Wyldhunt) maintains this fork independently. Changes include native Ollama chat, model discovery by capability, image batches, Lens-assisted research and selectable search backends, and improvements to page extraction and source attribution. We offered the initial changes back to the original project in [upstream pull request #5](https://github.com/Zone-Roam/ComfyUI-Live-Search/pull/5).

[Install](#install-this-fork) · [First run](#first-run-with-local-ollama) · [Data sharing](#choose-what-leaves-your-machine) · [Node reference](#node-reference) · [Troubleshooting](#troubleshooting-and-tests)

## Install this fork

Use the Git URL below to get this version. ComfyUI Manager may offer a different build. If the original node is already installed, back up its settings and keep only one copy active under `custom_nodes`. Both versions register the same node names.

From ComfyUI’s `custom_nodes` directory, run

```shell
git clone https://github.com/Wyldhunt/ComfyUI-Live-Search.git
cd ComfyUI-Live-Search
```

Alternatively, extract the [ZIP of this fork](https://github.com/Wyldhunt/ComfyUI-Live-Search/archive/refs/heads/main.zip) into `custom_nodes/ComfyUI-Live-Search`. Open the folder containing `requirements.txt`, then run **one** command using ComfyUI’s Python.

| Installation | Dependency command |
|---|---|
| Windows Desktop with `.venv` in the ComfyUI directory | `..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| Windows portable with `python_embeded` beside ComfyUI | `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` |
| Activated ComfyUI virtual environment | `python -m pip install -r requirements.txt` |

Restart ComfyUI and refresh the browser after installation or updates.

## First run with local Ollama

For a direct reply, connect **Live Search API Loader → Live Search Chat → Preview Any**. Choose **Ollama (Local)** and a text model, enter a prompt and run. See [Live Search Chat](#live-search-chat) for image batches and system messages.

For research with optional web search, use the agent workflow below.

1. Start Ollama with a chat model installed. Add **Live Search API Loader**, **Live Search Settings**, and **Live Search Agent** to the graph.
2. New **API Loader** nodes start on **Ollama (Local)**. Leave `base_url` and `api_key` blank for a standard local setup. Pick an installed `t2t_model`.
3. In **Settings**, select **T2T**, **English** and **Web Search OFF**. Connect the loader’s `model_config` and the settings node’s `search_settings` to the matching agent inputs.
4. Enter a question in the agent’s `prompt`, connect `answer` to **Preview Any** and run. An answer here confirms the model connection independently of the search service.
5. Switch **web search on** to try direct DuckDuckGo. Connect `source_urls` and `optimized_prompt` to two more preview nodes to inspect the sources and search query.

### Choose what leaves your machine

**Online TI2T sends every input image to the vision model. Any one of them may be uploaded to SerpApi for Google Lens.** The model reads your prompt, picks the most useful view and writes a short Lens query. After a separate check of the proposed upload and terms, the node uploads only the chosen image. If the selection is invalid or blocked, the node stops before uploading or searching.

This applies to saved TI2T workflows and the direct DuckDuckGo backend. Set `SERPAPI_API_KEY` before running. Only connect images you are willing to share. For local image analysis without an upload, use a local Ollama model with web search off.

**T2T skips Lens.** The backend selector controls where the text query goes in either mode. Workflows saved with the old combined Lens and Light option use DuckDuckGo Light for the text query.

| Settings | Where the data goes |
|---|---|
| Web Search OFF | Only the configured model provider receives the request. Use a local model and local server for private work. |
| DuckDuckGo (default) | The text query goes to DuckDuckGo. The node reads result pages. In T2T this needs no SerpApi key. |
| SerpApi (DuckDuckGo Light) or SerpApi (DuckDuckGo) | SerpApi receives the text query. The node reads pages from the organic results. |
| SerpApi (DuckDuckGo Images) | SerpApi receives keywords. The node downloads candidate images and reads their hosting pages. The vision provider receives candidate previews. |

SerpApi searches may use account credits. The selected model provider also receives the prompt, applicable images and any excerpts used for the answer. Generated search terms may reveal details visible in a photo. With web search on, coordinates in the prompt may go to Nominatim and weather or time requests may go to Open-Meteo. Only use a trusted search proxy. Ollama calls bypass the search proxy.

### Content controls

In **Live Search Agent**, `serp_safe` guides search wording, selected images, descriptions and answers in every mode. All levels prohibit searches for illegal material or assistance with illegal acts. Lawful research about sensitive subjects remains possible.

| Setting | Model instruction |
|---|---|
| Strict | `not_approved` keeps results safe for work. |
| Moderate or Default | `no_hardcore` permits mature R-rated themes and excludes explicit sexual acts. |
| Off | `approved` permits lawful, consensual adult material when requested. |

Standard DuckDuckGo and Images on SerpApi receive the matching filter. DuckDuckGo Light lacks a Safe Search parameter, and direct DDGS support varies by version. The model checks still apply. Lens uses its own filter. Strict forces active filtering, Moderate keeps Lens defaults unless tightened, and Off permits unfiltered Lens results. An explicit `lens_safe` of `active` always tightens the Lens stage.

The configured model checks the request before uploads and searches, checks rewritten queries before sending them and reviews the final response and selected photos. A blocked or invalid decision stops the relevant action and withholds all result fields. A later check cannot undo an earlier request. Sites can serve different material from what their links describe. Model decisions and provider filters can make mistakes. They cannot guarantee legality or replace supervision. Use a trusted model, inspect imported workflows and keep your ComfyUI server private.

These checks can add up to three model calls per run. Online TI2T uses one additional vision call to plan the Lens search, regardless of batch size. With web search off, only the answer review runs after generation. Cloud model calls may incur provider charges. Ollama `keep_alive` set to `0s` can cause a reload on every call.

## Identify a tree from a photo

1. Set `SERPAPI_API_KEY` in this node’s local `.env` file and restart ComfyUI. See [configuration](#configuration).
2. Connect **Load Image** to the agent’s `image` input. Choose a vision model under `ti2t_model`.
3. Select **TI2T**, **web search on**, **SerpApi (DuckDuckGo)** and three results. You can use any of the four backends.
4. Ask *What tree is pictured? Which visible features support the identification?*

In a two-image test, the vision model chose the second image and wrote *brightly colored striped bark tree identification* for Lens. Three matches suggested rainbow eucalyptus. The model then wrote *Rainbow Eucalyptus bark features* for the selected DuckDuckGo backend. Treat a visual match as a clue and check the cited pages before relying on an identification.

**TI2T can use one SerpApi credit for Lens and a second if you choose a SerpApi text backend**. A ComfyUI cache hit uses no search credits. The node resizes and JPEG-encodes the upload copy if needed to fit the [SerpApi upload limit](https://serpapi.com/image-api) and passes its temporary ID to [Google Lens](https://serpapi.com/google-lens-api). The model receives the question followed by the Lens matches and always generates a text query for TI2T, even when `optimize_query` is off. The final answer uses the matches and the second search’s snippets and page excerpts. An upload or Lens request failure stops the run. If Lens finds no matches, the text search still runs. If only Lens produces usable evidence, the answer includes a warning.

## Return a batch of images

Select **SerpApi (DuckDuckGo Images)**, set `ti2t_model` to a vision model and connect the agent’s fourth output, `image`, to **Preview Image**. Try *Show up to two distinct, clear photographs of rainbow eucalyptus bark and explain why they match.* Set `image_candidates` to 5 and `max_output_images` to 2. The model may return zero, one or two photos.

- **T2T** works without a reference photo. The text model can write the search query. The vision model evaluates the downloaded images and writes the answer.
- **TI2T** adds the input photo and Google Lens matches to the research.
- Turn on `pass_through_images` in **Live Search Settings** to append all input images after the ranked search results. For example, two selections and three inputs produce a five-image batch. The inputs keep their order and use `image_fit` to match the selected images. Only the search results count toward `max_output_images` and receive URLs, descriptions and metadata.
- If there are no selected images, the toggle passes through the original input batch at its original size. Blocked responses still suppress all images.
- Every image must be included in the agent’s content check. Vision-capable Ollama models support passthrough in both modes, even with web search off. Other providers support it in online TI2T or with one image in offline TI2T. In unsupported combinations the agent stops before sending any request.
- The node tries original files first, then thumbnails, and skips unreadable or duplicate images. Up to three spare results from the same response can replace failed downloads. This does not trigger another SerpApi query.
- Downloads are limited to 8 MiB and 16 million pixels per file. The node accepts JPEG, PNG, WebP and GIF, taking the first frame. The model sees previews up to 640 pixels on the long edge. Output resolution is independent of model context.
- The first **selected** photo sets the batch aspect ratio. The agent scales it to `image_megapixels` like ComfyUI’s **Scale Image to Total Pixels** (1 MP = 1,048,576 pixels). Later photos use the same dimensions. Use `pad` to preserve the entire photo or `center crop` to fill the frame. The model describes the full photo before cropping. Scaling up a thumbnail cannot restore detail.
- The model gets numbered candidates, available excerpts and the original question. It chooses a ranked subset. The node accepts only valid candidate IDs. If the batch is empty, only the image branch is skipped. Text and available sources remain accessible.
- The last links in `source_urls` are the selected image files in batch order, one per image. A thumbnail fallback uses the thumbnail URL. Original hosting pages may have their own terms for reuse.

## Node reference

### Live Search Chat

Connect the API Loader’s `model_config` to **💬 Live Search Chat**. Enter a `prompt` and optionally a `system_message`. Both accept multiline text or linked strings. Connect the single `reply` output to **Preview Any** or another node that accepts text.

- Text uses the loader’s `t2t_model`. Connecting an `image` switches to `ti2t_model` and sends the whole batch in order with the prompt. Some vision models miss images in a batch, so check the model with a simple pair of photos first.
- The configured provider receives the messages and any images. A blank system message is omitted. Chat makes one generation request per execution, with no search, Lens upload, research instructions or agent content review. Live Search Settings applies only to the agent.
- Each run is a single turn. Include any earlier conversation you need in the prompt. ComfyUI can reuse unchanged replies. Change the prompt or loader seed for a fresh run. Provider failures stop the node so downstream nodes only receive replies.

### Live Search API Loader

- **Ollama** uses `/api/tags` for installed models, [`/api/show`](https://docs.ollama.com/api-reference/show-model-details) for capabilities and `/api/chat` for inference. **Refresh Ollama models** checks for changes. Right-click the loader to enter an exact model tag manually.
- **T2T** uses `t2t_model` and lists completion models. **TI2T** uses `ti2t_model`, requires an image and lists models that support both completion and vision. Embedding-only models stay out of both lists.
- **Ollama receives the entire connected batch on every model call in either mode.** When attaching images in T2T, choose a vision-capable text model. Other providers receive the full batch in online TI2T, the first user image in offline TI2T and no user images in T2T. With DuckDuckGo Images, the selected vision provider also receives search previews in either mode.
- **Other providers** include OpenAI, Anthropic, Gemini, DeepSeek, SiliconFlow, Qwen, Doubao, Grok and custom OpenAI-compatible endpoints. The OpenAI adapter uses the Responses API for `gpt-5*` models.
- **Generation settings** include `temperature`, `timeout` in seconds and `max_tokens` per call. For Ollama, `max_tokens` maps to `num_predict`. Each context window needs room for its input, images, reasoning and output.

#### Ollama controls

These settings apply only to native Ollama calls. Expand advanced controls if your frontend hides them.

| Input | Effect |
|---|---|
| `seed` | Matches ComfyUI’s [Seed](https://docs.comfy.org/built-in-nodes/SeedNode) input. Accepts integers from 0 to 9,223,372,036,854,775,807 on 64-bit systems. Defaults to fixed. Choose increment, decrement or randomize to change the seed once per queued workflow. All Ollama calls in a run share that seed. Web results may still vary. |
| `reasoning_effort` | `default` leaves [thinking](https://docs.ollama.com/capabilities/thinking) to Ollama. `on` and `off` request true or false. Named levels use the native `think` field. Some models cannot turn thinking off completely. |
| `vision_reasoning_effort` | `inherit` uses the setting above. Override for all vision-slot calls, including the final T2T image selection. |
| `num_ctx` | Context tokens per call. 0 preserves your configured window. Large values may require additional memory. |
| `keep_alive` | Model residency between calls. `default` keeps the server setting, `0s` unloads after each call and `-1` keeps the model loaded. |
| `top_k`, `top_p`, `min_p` | Start at 40, 0.9 and 0 respectively. |
| `repeat_penalty`, `repeat_last_n` | Start at 1.0 and 64 tokens. A penalty of 1.0 is neutral. |
| `presence_penalty`, `frequency_penalty` | Both start at 0. Valid adjustments range from −2 to 2. |

These are general [Ollama sampling defaults](https://docs.ollama.com/modelfile#valid-parameters-and-values). The loader sends the displayed values to Ollama, overriding any corresponding Modelfile settings. Changing providers keeps your edits. Opening older workflows replaces the former −1 and −3 placeholders with the values above while keeping valid negative penalties. In API prompts, omit an option to inherit it from the model. Old API placeholders still work as omissions.

To share a seed across nodes or set one outside a subgraph, connect ComfyUI’s built-in **Seed** to the loader’s `seed` input. When linked, set the control on the source node. For exact values in browser workflows, stay at or below 9,007,199,254,740,991 to avoid JavaScript rounding. Saved browser workflows using the former −1 setting migrate to 0 with Randomize. For API prompts, omit the seed to keep Ollama's default or supply an in-range integer.

The menus read named efforts from `/api/show` when available. Some thinking models report no levels. For these, Ollama’s legacy names may be accepted without a distinct effect. Use `default` when unsure. A saved level unsupported by the active model can be changed in the loader. The agent returns the answer and excludes Ollama’s separate thinking field.

### Live Search Settings

| Input | Effect |
|---|---|
| `mode` | Selects the T2T or TI2T model slot. |
| `enable_web_search` | Switches between direct model answers and research. |
| `search_backend` | Selects the backend for text queries. Defaults to direct DuckDuckGo. |
| `num_results` | Limits Lens matches and web page excerpts per search to 1–10. |
| `image_candidates` | Number of image previews to evaluate, up to 12. The default 0 follows `num_results`. More images use more context. |
| `max_output_images` | Upper limit of 1–10 selected search images, default 3. No minimum selection. |
| `pass_through_images` | Off by default. Append all connected images to the batch after the search results. |
| `image_megapixels`, `image_fit` | Target 0.01–4 MP per image, default 1. Use 0 for legacy sizing with a 1,024-pixel edge limit and black padding. Extreme shapes requiring over 8,192 pixels on one edge are skipped. |
| `output_language` | English or Chinese for the answer. |
| `optimize_query` | Generates English search terms. In T2T, switching this off sends the original prompt. Online TI2T always writes a query after Lens. |
| `proxy` | Optional proxy URL for search and page requests. |

#### SerpApi filters

The node sends only filters supported by the active search stage. Direct DuckDuckGo uses its own Safe Search option and ignores SerpApi-specific filters. Online TI2T also uses the Lens settings.

| Stage | Options |
|---|---|
| All SerpApi searches | `serp_no_cache` bypasses SerpApi’s cache when the agent actually runs and may use extra credits. `serp_zero_trace` requires Cloud or Enterprise and covers searches only. The separate [image upload](https://serpapi.com/image-api) still occurs in online TI2T. |
| [DuckDuckGo](https://serpapi.com/duckduckgo-search-api), [Light](https://serpapi.com/duckduckgo-light-api) and Images | `serp_region` accepts a region such as `us-en`. `serp_time` filters by day, week, month or year. For standard and Light, choose Custom and enter `serp_date_range` as `2024-01-01..2024-12-31`. |
| Standard DuckDuckGo and Images | `serp_safe` adjusts Safe Search and `serp_start` skips a number of results. Each run requests a single page. |
| [DuckDuckGo Images](https://serpapi.com/duckduckgo-images-api) | `image_size`, `image_color`, `image_type`, `image_layout`, `image_license` and `hide_ai_images` filter results before downloading. The license value `Any` means all Creative Commons. Choose Default for no license filter. Verify reuse rights at the original page. |
| [Google Lens](https://serpapi.com/google-lens-api) | Choose `lens_type`, `lens_language`, `lens_country`, `lens_safe` and `lens_auto_crop`. The model writes the query from your prompt and images for `visual_matches` and `all`. With `exact_matches`, it chooses the image and sends no text. Older workflows' manual Lens queries are ignored. |

### Live Search Agent

Connect `model_config` and `search_settings`. Supply a `prompt` and optionally an `image` batch. Leave `role` blank for a general research agent, or add guidance for a particular topic or audience.

**Reuse results.** Keep the API Loader seed (or its connected seed) fixed. While the inputs and upstream nodes stay unchanged and the result remains cached, ComfyUI reuses all outputs. Editing only a downstream node costs no extra model calls or searches. Give the sampler its own seed if you want to randomize image generation independently.

**Refresh a search.** Choose a new seed value or change the prompt or settings. This also lets you retry an error returned as answer text, which ComfyUI can cache. `serp_no_cache` only affects SerpApi. Restarting ComfyUI, disabling caching or evicting the result can cause another run.

| Output | What to inspect |
|---|---|
| `answer` | The prompt asks the model to separate what it sees from cited web findings. It may add background facts only when very confident and should mark them as unverified by this search. |
| `source_urls` | One link per line. Web citations come first, followed by selected direct image URLs in batch order. |
| `optimized_prompt` | The actual text query, or a direct-response status with web search off. |
| `image` | One ComfyUI IMAGE batch of selected search images followed by any enabled input images. Skipped when empty. |
| `image_descriptions` | Numbered text descriptions in the answer language, one per selected image in batch order. Empty when no images were selected. |
| `image_metadata_json` | JSON string containing an array in batch order, or `[]`. Each record has a zero-based `batch_index`, one-based `candidate_id`, `description`, `title`, `page_url`, `image_url`, `original_url`, `thumbnail_url`, `used_thumbnail`, oriented download dimensions (`source_width`, `source_height`), output `width`, `height` and `fit`. |

## Configuration

For local Ollama with web search off, or with direct DuckDuckGo in T2T, you can skip this step. For other setups, create `.env` beside `__init__.py` using [the example](.env.example) as a guide. Set only the values you need and restart ComfyUI.

- `LIVE_SEARCH_OLLAMA_URL` sets the server used for discovery and default inference. The local default is `http://127.0.0.1:11434`. Changing the workflow’s `base_url` alone changes inference only.
- `SERPAPI_API_KEY` belongs in server configuration. The loader’s `api_key` is for the model provider.
- For the default endpoint, model keys are read in order from the node, environment variables, `.env`, then [`api_config.json`](api_config_example.json). Stored keys stay with the configured endpoint. Avoid saving secrets in workflows or image metadata.

## Troubleshooting and tests

- **Preview Image fails validation with “tuple index out of range”** — Restart the ComfyUI server and reload the editor after updating. A workflow may show new sockets while the running server still has the previous output list.

- **“No connection adapters”** — Clear a bare address such as `127.0.0.1:11434` or include the scheme, as in `http://127.0.0.1:11434`. Existing Ollama URLs ending in `/v1` are accepted.
- **Empty or incompatible dropdown** — Check that Ollama is running, refresh the list and verify that the active model supports your inputs. Saved tags are retained.
- **SerpApi timeout** — Lens and DuckDuckGo Images wait up to 90 seconds for a response. Check your dashboard before rerunning. The node does not retry a paid search automatically.
- **No DuckDuckGo results** — A verification page can appear as an empty result. Retry later or explicitly choose another backend. The node does not switch text backends on failure.

Run the offline tests from the repository root with ComfyUI’s Python environment active and Node.js available.

```shell
python -m unittest discover -s tests
node tests/dropdowns.mjs
```

## Original workflow examples

| [Landmark and weather](images/ScreenShot_2025-11-26_031749_809.png) | [Image description](images/ScreenShot_2025-11-26_023515_251.png) | [Coordinates and weather](images/ScreenShot_2025-11-26_184426_283.png) |
|---|---|---|
| ![Landmark workflow](images/ScreenShot_2025-11-26_031749_809.png) | ![Image description workflow](images/ScreenShot_2025-11-26_023515_251.png) | ![Coordinate workflow](images/ScreenShot_2025-11-26_184426_283.png) |

The original project credits [comfyui_LLM_party](https://github.com/heshengtao/comfyui_LLM_party) for inspiring its modular design.
