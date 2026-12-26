# ComfyUI Live Search

[中文文档](README_CN.md) · [Original project](https://github.com/Zone-Roam/ComfyUI-Live-Search) · [Fork on GitHub](https://github.com/Wyldhunt/ComfyUI-Live-Search) · [Apache 2.0](LICENSE)

Ask a question, connect an image batch, or do both. Live Search can answer using a local Ollama model, look up current information on the web, or use the first image to guide a reverse image search. The agent returns the answer, source links and search query as separate outputs.

## About this fork

[Zone-Roam](https://github.com/Zone-Roam) created [ComfyUI-Live-Search](https://github.com/Zone-Roam/ComfyUI-Live-Search) and released it under the [Apache License 2.0](LICENSE). Thank you for building the original three-node workflow and sharing it with the community.

[Wyldhunt](https://github.com/Wyldhunt) maintains this fork independently. Changes include native Ollama chat, model discovery by capability, image batches, optional Google Lens and SerpApi search, and improvements to page extraction and source attribution. We offered these changes back to the original project in [upstream pull request #5](https://github.com/Zone-Roam/ComfyUI-Live-Search/pull/5).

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

1. Start Ollama with a chat model installed. Add **Live Search API Loader**, **Live Search Settings**, and **Live Search Agent** to the graph.
2. In **API Loader**, select **Ollama (Local)**. Leave `base_url` and `api_key` blank for a standard local setup. Pick an installed `t2t_model`.
3. In **Settings**, select **T2T**, **English** and **Web Search OFF**. Connect the loader’s `model_config` and the settings node’s `search_settings` to the matching agent inputs.
4. Enter a question in the agent’s `prompt`, connect `answer` to **Preview Any** and run. An answer here confirms the model connection independently of the search service.
5. Switch **Web Search ON** to try direct DuckDuckGo. Connect `source_urls` and `optimized_prompt` to two more preview nodes to inspect the sources and search query.

### Choose what leaves your machine

| Settings | Where the data goes |
|---|---|
| Web Search OFF | Only the configured model provider receives the request. Use a local model and local server for private work. |
| DuckDuckGo (default) | The text query goes to DuckDuckGo. The node reads result pages. No SerpApi key is needed. |
| SerpApi (DuckDuckGo Light) or SerpApi (DuckDuckGo) | SerpApi receives the text query. The node reads pages from the organic results. |
| SerpApi (DuckDuckGo Images) | SerpApi receives keywords. The node looks for pages hosting matching images. |
| SerpApi (Google Lens + DuckDuckGo Light) | **TI2T uploads a copy of the first image to SerpApi for Lens**, then sends a generated text query to Light. T2T uses Light only. |

SerpApi searches may use account credits. The selected model provider also receives the prompt, applicable images and any excerpts used for the answer. Generated search terms may reveal details visible in a photo. With web search on, coordinates in the prompt may go to Nominatim and weather or time requests may go to Open-Meteo. Only use a trusted search proxy. Ollama calls bypass the search proxy.

## Identify a tree from a photo

1. Set `SERPAPI_API_KEY` in this node’s local `.env` file and restart ComfyUI. See [configuration](#configuration).
2. Connect **Load Image** to the agent’s `image` input. Choose a vision model under `ti2t_model`.
3. Select **TI2T**, **Web Search ON**, **SerpApi (Google Lens + DuckDuckGo Light)** and three results.
4. Ask *What tree is pictured? Which visible features support the identification?*

In a test with a rainbow eucalyptus photo, the model generated the query *Rainbow eucalyptus Eucalyptus deglupta multicolored bark identification*. Lens titles suggested a name. The text search supplied pages about the tree’s distinctive bark. Treat a visual match as a clue and check the cited pages before relying on an identification.

**A combined run can use two search credits**, including on reruns. The node resizes and JPEG-encodes the upload copy if needed to fit the [SerpApi upload limit](https://serpapi.com/image-api) and passes its temporary ID to [Google Lens](https://serpapi.com/google-lens-api). The model receives the question followed by the match titles and always generates a text query for this flow, even when `optimize_query` is off. An upload or Lens request failure stops the run. If Lens finds no matches, the text search still runs. If only Lens produces usable evidence, the answer includes a warning.

## Node reference

### Live Search API Loader

- **Ollama** uses `/api/tags` for installed models, [`/api/show`](https://docs.ollama.com/api-reference/show-model-details) for capabilities and `/api/chat` for inference. **Refresh Ollama models** checks for changes. Right-click the loader to enter an exact model tag manually.
- **T2T** uses `t2t_model` and lists completion models. **TI2T** uses `ti2t_model`, requires an image and lists models that support both completion and vision. Embedding-only models stay out of both lists.
- **Ollama receives the entire connected batch on every model call in either mode.** When attaching images in T2T, choose a vision-capable text model. Other providers receive the first image in TI2T and no images in T2T.
- **Other providers** include OpenAI, Anthropic, Gemini, DeepSeek, SiliconFlow, Qwen, Doubao, Grok and custom OpenAI-compatible endpoints. The OpenAI adapter uses the Responses API for `gpt-5*` models.
- **Generation settings** include `temperature`, `timeout` in seconds and `max_tokens` per call. For Ollama, `max_tokens` maps to `num_predict`. Configure the context window on the Ollama server. Each call needs room for its input, images, reasoning and output.

### Live Search Settings

| Input | Effect |
|---|---|
| `mode` | Selects the T2T or TI2T model slot. |
| `enable_web_search` | Switches between direct model answers and research. |
| `search_backend` | Selects the search service. Older workflows default to direct DuckDuckGo. |
| `num_results` | Requests 1–10 sources per search. With Lens and Light, three can yield up to six sources. |
| `output_language` | English or Chinese for the answer. |
| `optimize_query` | Generates English search terms. Switching this off sends the original prompt as the query, except in the combined Lens flow. |
| `proxy` | Optional proxy URL for search and page requests. |

### Live Search Agent

Connect `model_config` and `search_settings`. Supply a `prompt` and optionally an `image` batch and a custom `role` to guide the response.

| Output | What to inspect |
|---|---|
| `answer` | The prompt asks the model to separate what it sees from cited web findings. It may add background facts only when very confident and should mark them as unverified by this search. |
| `source_urls` | One link per line in citation order. The node uses search snippets when page extraction fails and a snippet is available. |
| `optimized_prompt` | The actual text query, or a direct-response status with web search off. |

## Configuration

For local Ollama and direct DuckDuckGo, you can skip this step. For other setups, create `.env` beside `__init__.py` using [the example](.env.example) as a guide. Set only the values you need and restart ComfyUI.

- `LIVE_SEARCH_OLLAMA_URL` sets the server used for discovery and default inference. The local default is `http://127.0.0.1:11434`. Changing the workflow’s `base_url` alone changes inference only.
- `SERPAPI_API_KEY` belongs in server configuration. The loader’s `api_key` is for the model provider.
- For the default endpoint, model keys are read in order from the node, environment variables, `.env`, then [`api_config.json`](api_config_example.json). Stored keys stay with the configured endpoint. Avoid saving secrets in workflows or image metadata.

## Troubleshooting and tests

- **“No connection adapters”** — Clear a bare address such as `127.0.0.1:11434` or include the scheme, as in `http://127.0.0.1:11434`. Existing Ollama URLs ending in `/v1` are accepted.
- **Empty or incompatible dropdown** — Check that Ollama is running, refresh the list and verify that the active model supports your inputs. Saved tags are retained.
- **No DuckDuckGo results** — A verification page can appear as an empty result. Retry later or explicitly choose another backend. The node never switches to paid search automatically.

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
