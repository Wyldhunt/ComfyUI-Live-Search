# ComfyUI Live Search

[English](README.md) · [原项目](https://github.com/Zone-Roam/ComfyUI-Live-Search) · [本分支的 GitHub 仓库](https://github.com/Wyldhunt/ComfyUI-Live-Search) · [Apache 2.0](LICENSE)

在 ComfyUI 中提问、连接一批图片，或同时使用文字和图片。可以直接让本地 Ollama 模型回答，也可以联网查找资料，或先用第一张图片进行以图搜图。节点分别输出回答、来源链接和实际使用的搜索词。

## 关于本分支

[Zone-Roam](https://github.com/Zone-Roam) 创建了 [ComfyUI-Live-Search](https://github.com/Zone-Roam/ComfyUI-Live-Search)，并以 [Apache 2.0 许可证](LICENSE) 开源。感谢原作者设计了这套三节点工作流并与社区分享。

本分支由 [Wyldhunt](https://github.com/Wyldhunt) 独立维护。改动包括 Ollama 原生对话、按能力筛选模型、批量图片输入、可选的 Google Lens 和 SerpApi 搜索，以及网页正文提取和来源标注方面的改进。这些改动已通过[拉取请求 #5](https://github.com/Zone-Roam/ComfyUI-Live-Search/pull/5) 提交给原项目。

[安装](#安装本分支) · [首次运行](#首次运行本地-ollama) · [数据流向](#数据会发往哪里) · [节点参考](#节点参考) · [常见问题](#常见问题与测试)

## 安装本分支

请使用下方的 Git 地址获取本版本。ComfyUI Manager 中的版本可能不同。如果已经安装原版，请先备份配置。两个版本注册相同的节点名称，因此在 `custom_nodes` 中只启用其中一个。

进入 ComfyUI 的 `custom_nodes` 目录，运行以下命令。

```shell
git clone https://github.com/Wyldhunt/ComfyUI-Live-Search.git
cd ComfyUI-Live-Search
```

也可以下载[本分支的 ZIP 文件](https://github.com/Wyldhunt/ComfyUI-Live-Search/archive/refs/heads/main.zip)，解压到 `custom_nodes/ComfyUI-Live-Search`。进入包含 `requirements.txt` 的目录，按 ComfyUI 使用的 Python 环境选择下列**一条**命令。

| 安装环境 | 安装依赖 |
|---|---|
| Windows 桌面版，`.venv` 在 ComfyUI 目录内 | `..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| Windows 便携版，`python_embeded` 与 ComfyUI 同级 | `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` |
| 已激活 ComfyUI 虚拟环境 | `python -m pip install -r requirements.txt` |

安装或更新后请重启 ComfyUI 并刷新浏览器。

## 首次运行本地 Ollama

1. 启动 Ollama，确保已安装对话模型。在画布中添加 **Live Search API Loader**、**Live Search Settings** 和 **Live Search Agent**。
2. 在 **API Loader** 中选择 **Ollama (Local)**。使用默认本地服务时留空 `base_url` 和 `api_key`，然后在 `t2t_model` 中选择已安装的模型。
3. 在 **Settings** 中选择 **T2T**、**中文** 和 **Web Search OFF**。将加载器的 `model_config` 及设置节点的 `search_settings` 分别连接到 Agent 的同名输入。
4. 在 Agent 的 `prompt` 中输入问题，将 `answer` 连接到 **Preview Any** 并运行。先在关闭搜索的情况下确认模型可以回答。
5. 切换到 **Web Search ON**，尝试直接使用 DuckDuckGo。可将 `source_urls` 和 `optimized_prompt` 分别连接到预览节点，查看来源和搜索词。

### 数据会发往哪里

| 设置 | 数据流向 |
|---|---|
| Web Search OFF | 仅访问所选模型服务。处理私密内容时，请使用本地服务和本地模型。 |
| DuckDuckGo（默认） | 向 DuckDuckGo 发送文字搜索词，然后读取结果网页。无需 SerpApi 密钥。 |
| SerpApi (DuckDuckGo Light) 或 SerpApi (DuckDuckGo) | 向 SerpApi 发送文字搜索词，然后读取自然搜索结果中的网页。 |
| SerpApi (DuckDuckGo Images) | 向 SerpApi 发送关键词，查找包含匹配图片的网页。 |
| SerpApi (Google Lens + DuckDuckGo Light) | **TI2T 会向 SerpApi 上传首张图片的副本供 Lens 搜索**，再将生成的搜索词发送给 Light。T2T 仅使用 Light。 |

使用 SerpApi 搜索可能消耗账户额度。所选模型服务还会收到问题、适用的图片和用于回答的网页摘录。生成的搜索词可能透露照片中的细节。开启联网后，提示词中的坐标可能发送至 Nominatim，天气或时间查询可能发送至 Open-Meteo。请仅使用可信的搜索代理。Ollama 调用不经过搜索代理。

## 根据照片识别树种

1. 在本节点的 `.env` 文件中设置 `SERPAPI_API_KEY` 并重启 ComfyUI。详见[配置](#配置)。
2. 将 **Load Image** 连接到 Agent 的 `image` 输入，在 `ti2t_model` 中选择视觉模型。
3. 选择 **TI2T**、**Web Search ON**、**SerpApi (Google Lens + DuckDuckGo Light)**，将结果数设为 3。
4. 提问“照片中是什么树？哪些可见特征支持这一判断？”

在彩虹桉照片的测试中，模型生成了搜索词 *Rainbow eucalyptus Eucalyptus deglupta multicolored bark identification*。Lens 匹配标题提供了树种线索，文字搜索找到介绍树皮特征的网页。视觉匹配只能提供线索，重要结论请核对原文。

**每次运行组合搜索可能消耗两次搜索额度**，重复运行也可能计费。节点会在必要时缩放首张图片的副本并将它转换为 JPEG，以符合 [SerpApi 上传限制](https://serpapi.com/image-api)，再把临时图片 ID 传给 [Google Lens](https://serpapi.com/google-lens-api)。模型根据原始问题和追加的匹配标题生成搜索词。即使关闭 `optimize_query`，此组合流程也会生成搜索词。上传或 Lens 请求失败时停止。若 Lens 未找到匹配，仍会继续文字搜索。若仅有 Lens 结果可用，回答中会附上提示。

## 节点参考

### Live Search API Loader

- **Ollama** 通过 `/api/tags` 获取已安装模型，通过 [`/api/show`](https://docs.ollama.com/api-reference/show-model-details) 查询能力，通过 `/api/chat` 生成回答。点击 **Refresh Ollama models** 刷新，右键点击加载器可手动输入完整标签。
- **T2T** 使用 `t2t_model`，列出支持文本生成的模型。**TI2T** 使用 `ti2t_model`，必须连接图片，列出同时支持文本生成和视觉的模型。纯嵌入模型不列入这两个菜单。
- **两种模式下每次调用 Ollama 都会发送整批图片。** 在 T2T 中连接图片时，请选择支持视觉的文本模型。其他提供商在 TI2T 中只接收首张图片，在 T2T 中不接收图片。
- **其他提供商** 包括 OpenAI、Anthropic、Gemini、DeepSeek、硅基流动、通义千问、豆包、Grok 及兼容 OpenAI 的自定义服务。OpenAI 适配器对 `gpt-5*` 模型使用 Responses API。
- **生成参数** 包括 `temperature`、以秒为单位的 `timeout` 和每次调用的输出上限 `max_tokens`。Ollama 将 `max_tokens` 映射为 `num_predict`。上下文窗口由 Ollama 服务端设置，每次调用需为输入、图片、推理和输出留出空间。

### Live Search Settings

| 输入 | 作用 |
|---|---|
| `mode` | 选择 T2T 或 TI2T 模型。 |
| `enable_web_search` | 切换直接回答和联网搜索。 |
| `search_backend` | 选择搜索服务。旧工作流默认直接使用 DuckDuckGo。 |
| `num_results` | 每次搜索请求 1 到 10 条来源。组合搜索设为 3 时，两组最多共 6 条。 |
| `output_language` | 回答使用中文或英文。 |
| `optimize_query` | 生成英文搜索词。关闭时使用原始问题搜索，Lens 组合流程除外。 |
| `proxy` | 用于搜索和访问网页的可选代理。 |

### Live Search Agent

连接 `model_config` 和 `search_settings`。输入问题 `prompt`，可选接入图片批次 `image` 和自定义角色提示词 `role`。

| 输出 | 内容 |
|---|---|
| `answer` | 提示模型区分图像观察、带引用的网页信息和非常有把握的背景知识，并注明哪些知识未经本次搜索验证。 |
| `source_urls` | 每行一个链接，顺序对应引用编号。网页提取失败时会使用可用的搜索摘要。 |
| `optimized_prompt` | 实际文字搜索词。关闭联网时显示直接回答的状态。 |

## 配置

本地 Ollama 和直接 DuckDuckGo 搜索可跳过此步。其他配置可参考[示例](.env.example)，在 `__init__.py` 旁创建 `.env`。仅填写所需的值并重启 ComfyUI。

- `LIVE_SEARCH_OLLAMA_URL` 设置模型发现及默认推理的服务器地址，默认为 `http://127.0.0.1:11434`。单独更改工作流的 `base_url` 只影响推理。
- `SERPAPI_API_KEY` 在服务端设置。加载器的 `api_key` 用于模型提供商。
- 使用默认地址时，模型密钥按节点输入、环境变量、`.env`、[`api_config.json`](api_config_example.json) 的顺序读取。保存的密钥仅用于已配置的服务地址。避免在工作流或图片元数据中保存密钥。

## 常见问题与测试

- **“No connection adapters”** — 请清空 `127.0.0.1:11434` 这样的裸地址，或填写完整的 `http://127.0.0.1:11434`。仍兼容以 `/v1` 结尾的 Ollama 地址。
- **模型列表为空或不兼容** — 检查 Ollama 是否运行，刷新列表并确认当前模型支持输入类型。已保存的标签会保留。
- **DuckDuckGo 没有返回结果** — 验证页面可能表现为空结果。请稍后重试，或手动选择其他服务。节点不会自动切换到付费搜索。

激活 ComfyUI 的 Python 环境并确保 Node.js 可用后，可在仓库根目录运行离线测试。

```shell
python -m unittest discover -s tests
node tests/dropdowns.mjs
```

## 原版工作流示例

| [地标和天气](images/ScreenShot_2025-11-26_031749_809.png) | [图片描述](images/ScreenShot_2025-11-26_023515_251.png) | [坐标和天气](images/ScreenShot_2025-11-26_184426_283.png) |
|---|---|---|
| ![地标工作流](images/ScreenShot_2025-11-26_031749_809.png) | ![图片描述工作流](images/ScreenShot_2025-11-26_023515_251.png) | ![坐标工作流](images/ScreenShot_2025-11-26_184426_283.png) |

原项目感谢 [comfyui_LLM_party](https://github.com/heshengtao/comfyui_LLM_party) 为模块化设计提供灵感。

