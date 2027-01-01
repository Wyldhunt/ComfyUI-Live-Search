# ComfyUI Live Search

[English](README.md) · [原项目](https://github.com/Zone-Roam/ComfyUI-Live-Search) · [本分支的 GitHub 仓库](https://github.com/Wyldhunt/ComfyUI-Live-Search) · [Apache 2.0](LICENSE)

在 ComfyUI 中提问、连接一批图片，或同时使用文字和图片。可以直接让本地 Ollama 模型回答，也可以联网查找资料，或让模型从整批图片中选出一张进行以图搜图。节点分别输出回答、来源链接和实际使用的文字搜索词。使用 DuckDuckGo 图片搜索时还可以输出由视觉模型选出的一批图片。

## 关于本分支

[Zone-Roam](https://github.com/Zone-Roam) 创建了 [ComfyUI-Live-Search](https://github.com/Zone-Roam/ComfyUI-Live-Search)，并以 [Apache 2.0 许可证](LICENSE) 开源。感谢原作者设计了这套三节点工作流并与社区分享。

本分支由 [Wyldhunt](https://github.com/Wyldhunt) 独立维护。改动包括 Ollama 原生对话、按能力筛选模型、批量图片输入、Google Lens 辅助检索和可选的文字搜索服务，以及网页正文提取和来源标注方面的改进。最初的改动已通过[拉取请求 #5](https://github.com/Zone-Roam/ComfyUI-Live-Search/pull/5) 提交给原项目。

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

直接对话时，连接 **Live Search API Loader → Live Search Chat → Preview Any**。选择 **Ollama (Local)** 和文本模型，输入提示词后运行。图片批次和系统消息的用法见 [Live Search Chat](#live-search-chat)。

需要研究或联网搜索时，使用以下 Agent 工作流。

1. 启动 Ollama，确保已安装对话模型。在画布中添加 **Live Search API Loader**、**Live Search Settings** 和 **Live Search Agent**。
2. 新建的 **API Loader** 默认选择 **Ollama (Local)**。使用默认本地服务时留空 `base_url` 和 `api_key`，然后在 `t2t_model` 中选择已安装的模型。
3. 在 **Settings** 中选择 **T2T**、**中文** 和 **Web Search OFF**。将加载器的 `model_config` 及设置节点的 `search_settings` 分别连接到 Agent 的同名输入。
4. 在 Agent 的 `prompt` 中输入问题，将 `answer` 连接到 **Preview Any** 并运行。先在关闭搜索的情况下确认模型可以回答。
5. 切换到 **开启联网搜索**，尝试直接使用 DuckDuckGo。可将 `source_urls` 和 `optimized_prompt` 分别连接到预览节点，查看来源和搜索词。

### 数据会发往哪里

**联网 TI2T 会将全部输入图片发给视觉模型，其中任何一张都可能被上传到 SerpApi，供 Google Lens 搜索。** 模型根据问题选出最有帮助的一张图片，并生成简短的 Lens 搜索词。通过单独的上传和搜索词审核后，节点仅上传选中的图片。若模型选择无效或审核未通过，节点会在上传或搜索前停止。

这也适用于旧版 TI2T 工作流和直接使用 DuckDuckGo 的情况。请先配置 `SERPAPI_API_KEY`，仅连接允许共享的图片。若只想在本地分析图片，请使用本地 Ollama 模型并关闭联网搜索。

**T2T 跳过 Lens。** 两种模式都使用所选的后端搜索文字关键词。旧工作流中原先的 Lens 与 Light 组合选项会自动映射为 DuckDuckGo Light。

| 设置 | 数据流向 |
|---|---|
| Web Search OFF | 仅访问所选模型服务。处理私密内容时，请使用本地服务和本地模型。 |
| DuckDuckGo（默认） | 向 DuckDuckGo 发送文字搜索词，然后读取结果网页。T2T 模式下无需 SerpApi 密钥。 |
| SerpApi (DuckDuckGo Light) 或 SerpApi (DuckDuckGo) | 向 SerpApi 发送文字搜索词，然后读取自然搜索结果中的网页。 |
| SerpApi (DuckDuckGo Images) | 向 SerpApi 发送关键词，下载候选图片并读取来源网页。视觉模型服务会收到候选图片的预览。 |

使用 SerpApi 搜索可能消耗账户额度。所选模型服务还会收到问题、适用的图片和用于回答的网页摘录。生成的搜索词可能透露照片中的细节。开启联网后，提示词中的坐标可能发送至 Nominatim，天气或时间查询可能发送至 Open-Meteo。请仅使用可信的搜索代理。Ollama 调用不经过搜索代理。

### 内容控制

在 **Live Search Agent** 中，`serp_safe` 在所有模式下控制查询措辞、图片选择、图片描述和回答。所有等级都禁止搜寻非法材料或协助违法行为，仍允许合法研究敏感话题。

| 设置 | 模型要求 |
|---|---|
| Strict | `not_approved` 只允许适合工作场所的内容。 |
| Moderate 或 Default | `no_hardcore` 允许 R 级成人题材，排除露骨性行为。 |
| Off | `approved` 允许按用户要求提供合法、自愿的成年人内容。 |

SerpApi 的 DuckDuckGo 标准版及图片搜索会收到相应筛选参数。Light 没有安全搜索参数，直接使用 DDGS 时效果取决于版本，模型仍会执行检查。Strict 强制开启 Lens 过滤，Moderate 默认沿用 Lens 的默认过滤，Off 允许关闭 Lens 过滤。显式选择 `lens_safe` 为 `active` 只会收紧 Lens 的筛选。

模型会在上传或搜索前检查请求，在发送改写过的查询前复核关键词，最后检查回答和所选图片。若模型拒绝或决定无效，会停止相应操作并隐藏所有结果字段。后续检查不能撤回已发出的请求。网站的实际内容可能与链接描述不同，模型和服务商都有可能误判，不能保证合法性。请使用可信模型，检查导入的工作流，并限制外部访问 ComfyUI。

这些检查每次运行最多增加三次模型调用。联网 TI2T 还会额外调用一次视觉模型来规划 Lens 搜索，调用次数不随输入图片数量增加。关闭联网时只在生成回答后增加一次检查。云端模型可能额外收费。Ollama 的 `keep_alive` 设为 `0s` 时每次调用都可能需要重新加载模型。

## 根据照片识别树种

1. 在本节点的 `.env` 文件中设置 `SERPAPI_API_KEY` 并重启 ComfyUI。详见[配置](#配置)。
2. 将 **Load Image** 连接到 Agent 的 `image` 输入，在 `ti2t_model` 中选择视觉模型。
3. 选择 **TI2T**、**开启联网搜索**、**SerpApi (DuckDuckGo)**，将结果数设为 3。其他三个搜索后端同样适用。
4. 提问“照片中是什么树？哪些可见特征支持这一判断？”

在两张图片的测试中，模型选中了第二张，并生成 Lens 搜索词 *brightly colored striped bark tree identification*。三条匹配结果都指向彩虹桉，模型随后为所选的 DuckDuckGo 后端生成了 *Rainbow Eucalyptus bark features*。视觉匹配只能提供线索，重要结论请核对原文。

**TI2T 使用 Lens 可能消耗一次 SerpApi 搜索额度，若文字搜索也使用 SerpApi 则可能再消耗一次**。命中 ComfyUI 缓存时不会发送搜索请求。节点会在必要时缩放所选图片的副本并将它转换为 JPEG，以符合 [SerpApi 上传限制](https://serpapi.com/image-api)，再把临时图片 ID 传给 [Google Lens](https://serpapi.com/google-lens-api)。模型根据原始问题和追加的匹配标题生成搜索词。即使关闭 `optimize_query`，联网 TI2T 也会生成搜索词。最终回答综合 Lens 匹配结果、文字搜索摘要和网页摘录。上传或 Lens 请求失败时停止。若 Lens 未找到匹配，仍会继续文字搜索。若仅有 Lens 结果可用，回答中会附上提示。

## 返回一批图片

选择 **SerpApi (DuckDuckGo Images)**，在 `ti2t_model` 中指定视觉模型，将 Agent 的第四个输出 `image` 连接至 **Preview Image**。例如可以提问“最多找两张不同的彩虹桉树皮清晰照片，并解释选择原因”。将 `image_candidates` 设为 5，`max_output_images` 设为 2，模型可返回零张、一张或两张。

- **T2T** 无需参考图片。文本模型可生成搜索词，视觉模型负责查看候选图片并回答。
- **TI2T** 还会结合输入图片和 Google Lens 匹配信息。
- 在 **Live Search Settings** 中开启 `pass_through_images` 后，所有输入图片会按原顺序追加到选中的搜索图片之后。例如选中两张搜索图片，另有三张输入图片，最终会输出五张。输入图片按 `image_fit` 匹配搜索图片的尺寸。只有搜索图片受 `max_output_images` 限制并附带链接、描述和元数据。
- 如果没有选中搜索图片，开启此选项后会按原尺寸输出输入批次。安全检查拦截的响应仍不会输出图片。
- 所有输出图片都必须经过 Agent 的内容检查。支持视觉的 Ollama 模型在两种模式下均可传递输入图片，关闭联网时也适用。其他提供商在联网 TI2T 下支持整批图片，离线 TI2T 下仅支持单张图片。不支持的组合会在发送请求前停止。
- 优先下载原图，失败后尝试缩略图。无法读取的图片和重复图片会被跳过。可以从同一次搜索的结果中最多再尝试三条，无需额外调用 SerpApi。
- 单个文件上限为 8 MiB、1600 万像素。支持 JPEG、PNG、WebP 和 GIF，取第一帧。模型预览图长边最多 640 像素，输出分辨率独立设置。
- 以模型选中的第一张图片的宽高比为准，按 ComfyUI **Scale Image to Total Pixels** 的算法缩放到 `image_megapixels`（1 MP = 1,048,576 像素）。其余图片使用相同尺寸。`pad` 补黑边保留全图，`center crop` 居中裁剪以填满画面。模型描述裁剪前的完整图片。放大缩略图无法还原原图细节。
- 模型结合候选图片、可用的网页摘录和原始问题，按相关性选择图片。节点只接受有效的候选编号。输出批次为空时，仅跳过图片分支，仍可使用文本和已有来源。
- `source_urls` 末尾按图片输出顺序列出实际使用的文件链接。使用缩略图时列出其链接。重复使用图片前请查看来源网站的相关条款。

## 节点参考

### Live Search Chat

将 API Loader 的 `model_config` 连接到 **💬 Live Search Chat**。填写提示词 `prompt` 和可选的系统消息 `system_message`。两者都支持多行文本或连接字符串输入。将唯一的文本输出 `reply` 连接到 **Preview Any** 或其他接收文本的节点。

- 纯文本使用加载器的 `t2t_model`。连接 `image` 后自动切换到 `ti2t_model`，并按原顺序将整批图片与提示词一起发送。部分视觉模型可能忽略批次中的图片，建议先用两张容易区分的图片进行测试。
- 只有所选模型服务会收到消息和图片。留空时不发送系统消息。每次执行只请求生成一次回答，不进行联网搜索、Lens 上传或 Agent 内容审核，也不添加研究指令。Live Search Settings 仅适用于 Agent。
- 每次运行都是独立的单轮对话。如需上下文，请将之前的对话放入提示词。输入不变时 ComfyUI 可复用缓存的回答。修改提示词或加载器种子即可重新运行。模型请求失败时节点停止，下游节点只会收到实际回答。

### Live Search API Loader

- **Ollama** 通过 `/api/tags` 获取已安装模型，通过 [`/api/show`](https://docs.ollama.com/api-reference/show-model-details) 查询能力，通过 `/api/chat` 生成回答。点击 **Refresh Ollama models** 刷新，右键点击加载器可手动输入完整标签。
- **T2T** 使用 `t2t_model`，列出支持文本生成的模型。**TI2T** 使用 `ti2t_model`，必须连接图片，列出同时支持文本生成和视觉的模型。纯嵌入模型不列入这两个菜单。
- **两种模式下每次调用 Ollama 都会发送整批图片。** 在 T2T 中连接图片时，请选择支持视觉的文本模型。其他提供商在联网 TI2T 中接收整批图片，离线 TI2T 中只接收首张用户图片，在 T2T 中不接收用户图片。使用 DuckDuckGo 图片搜索时，两种模式都会向视觉模型发送候选图片预览。
- **其他提供商** 包括 OpenAI、Anthropic、Gemini、DeepSeek、硅基流动、通义千问、豆包、Grok 及兼容 OpenAI 的自定义服务。OpenAI 适配器对 `gpt-5*` 模型使用 Responses API。
- **生成参数** 包括 `temperature`、以秒为单位的 `timeout` 和每次调用的输出上限 `max_tokens`。Ollama 将 `max_tokens` 映射为 `num_predict`。每次调用需为输入、图片、推理和输出留出上下文空间。

#### Ollama 参数

以下设置仅作用于 Ollama 原生接口。部分前端需要先展开高级选项。

| 输入 | 作用 |
|---|---|
| `seed` | 与 ComfyUI 内置的 [Seed](https://docs.comfy.org/built-in-nodes/SeedNode) 输入一致。64 位系统接受 0 至 9,223,372,036,854,775,807 的整数。默认为固定，也可选择递增、递减或随机，每次工作流入队更新一次。一次运行中的所有 Ollama 调用使用同一个种子，网络搜索结果仍可能变化。 |
| `reasoning_effort` | `default` 沿用模型设置，`on` 或 `off` 请求启用或关闭[思考](https://docs.ollama.com/capabilities/thinking)。具体等级通过原生 `think` 传递。部分模型不能完全关闭思考。 |
| `vision_reasoning_effort` | `inherit` 沿用上述设置。也可以单独设置视觉模型的等级，包括 T2T 的图片筛选。 |
| `num_ctx` | 每次调用的上下文长度。0 保留原有设置，增大后可能占用更多内存。 |
| `keep_alive` | 模型驻留时间。`default` 使用服务端设置，`0s` 每次调用后卸载，`-1` 持续驻留。 |
| `top_k`、`top_p`、`min_p` | 默认值依次为 40、0.9 和 0。 |
| `repeat_penalty`、`repeat_last_n` | 默认为 1.0 和 64 个词元。1.0 表示不施加重复惩罚。 |
| `presence_penalty`、`frequency_penalty` | 默认均为 0，可在 −2 到 2 之间调整。 |

以上是 [Ollama 的通用采样默认值](https://docs.ollama.com/modelfile#valid-parameters-and-values)。加载器将界面中的数值发送给 Ollama，覆盖 Modelfile 中对应的设置。切换提供商时保留已调整的数值。打开旧工作流时，原来的 −1 和 −3 占位值会替换为上述默认值，有效的负惩罚值仍会保留。使用 API 时可省略参数以沿用模型设置，旧版 API 占位值仍按省略处理。

如需跨节点共享种子或在子图外设置种子，可将 ComfyUI 内置的 **Seed** 节点连接到加载器的 `seed` 输入。连接后请在源节点上设置种子控制方式。为避免 JavaScript 舍入，需要精确保留数值的浏览器工作流请使用不超过 9,007,199,254,740,991 的种子。旧工作流中的 −1 会在浏览器加载时迁移为 0 并启用随机模式。使用 API 时可省略 seed 以保留 Ollama 默认值，或传入有效的非负整数。

下拉菜单从 `/api/show` 读取可用思考等级。某些模型支持思考但未列出等级，旧接口接受的等级不一定产生不同效果。不确定时请选 `default`。Agent 只返回回答，不包含 Ollama 单独提供的思考内容。

### Live Search Settings

| 输入 | 作用 |
|---|---|
| `mode` | 选择 T2T 或 TI2T 模型。 |
| `enable_web_search` | 切换直接回答和联网搜索。 |
| `search_backend` | 选择文字搜索服务，默认直接使用 DuckDuckGo。 |
| `num_results` | Lens 匹配和网页摘录各自的数量上限，范围 1 到 10。 |
| `image_candidates` | 最多供模型评估 12 张图片。默认 0 沿用 `num_results`，图片越多占用的上下文越大。 |
| `max_output_images` | 选中的搜索图片上限为 1 至 10 张，默认 3 张，允许返回零张。 |
| `pass_through_images` | 默认关闭。开启后将所有输入图片追加至搜索图片之后。 |
| `image_megapixels`、`image_fit` | 单张 0.01 至 4 MP，默认 1 MP。设为 0 使用旧模式，长边上限 1024 像素并补黑边。目标长边超过 8192 像素时跳过该图。 |
| `output_language` | 回答使用中文或英文。 |
| `optimize_query` | 生成英文搜索词。T2T 关闭此选项时使用原始问题搜索。联网 TI2T 始终在 Lens 搜索后生成搜索词。 |
| `proxy` | 用于搜索和访问网页的可选代理。 |

#### SerpApi 筛选

每个阶段只发送接口支持的参数。直接 DuckDuckGo 使用其自身的安全搜索选项，并忽略 SerpApi 专用参数。联网 TI2T 仍使用 Lens 设置。

| 接口 | 参数 |
|---|---|
| 所有 SerpApi 搜索 | `serp_no_cache` 仅在节点实际执行搜索时绕过 SerpApi 缓存，可能额外消耗额度。`serp_zero_trace` 仅限 Cloud 和 Enterprise，仅适用于搜索。联网 TI2T 仍需单独[上传图片](https://serpapi.com/image-api)。 |
| [DuckDuckGo](https://serpapi.com/duckduckgo-search-api)、[Light](https://serpapi.com/duckduckgo-light-api) 和图片搜索 | `serp_region` 设置地区（如 `us-en`），`serp_time` 可选最近一天、一周、一月或一年。标准版和 Light 支持 Custom，`serp_date_range` 格式为 `2024-01-01..2024-12-31`。 |
| 标准版和图片搜索 | `serp_safe` 设置安全搜索，`serp_start` 指定跳过的结果数。只请求一页。 |
| [图片搜索](https://serpapi.com/duckduckgo-images-api) | `image_size`、`image_color`、`image_type`、`image_layout`、`image_license` 和 `hide_ai_images` 在下载前生效。授权选择 Any 表示所有知识共享许可，Default 表示不过滤。请在原网站确认授权。 |
| [Google Lens](https://serpapi.com/google-lens-api) | `lens_language`、`lens_country`、`lens_safe` 和 `lens_auto_crop` 控制语言、国家、安全搜索和自动裁剪。`lens_type` 选 `visual_matches` 或 `all` 时，模型根据问题和图片生成搜索词。选 `exact_matches` 时，模型只选择图片，不发送文字。旧工作流中手动填写的 Lens 搜索词会被忽略。 |

### Live Search Agent

连接 `model_config` 和 `search_settings`。输入问题 `prompt`，也可以连接图片批次 `image`。留空 `role` 时，模型作为通用研究助手回答问题。也可以填写特定主题或读者的额外要求。

**复用搜索结果**　保持 API Loader 的种子或其上游种子为 `fixed`。输入和上游节点未变化且缓存仍然可用时，ComfyUI 会复用全部输出。只修改下游节点不会重新调用模型或搜索服务。若只想让图片生成结果随机变化，请为采样器使用独立的种子。

**重新搜索**　使用新的种子值，或修改问题或搜索设置。节点作为文本返回的错误信息也可能被缓存，遇到这种情况可用同样的方法重试。`serp_no_cache` 只影响 SerpApi。重启 ComfyUI、禁用缓存或缓存被清除后，节点可能再次运行。

| 输出 | 内容 |
|---|---|
| `answer` | 提示模型区分图像观察、带引用的网页信息和非常有把握的背景知识，并注明哪些知识未经本次搜索验证。 |
| `source_urls` | 每行一个链接，先按引用编号列出网页，再按输出顺序列出所选图片的直链。 |
| `optimized_prompt` | 实际文字搜索词。关闭联网时显示直接回答的状态。 |
| `image` | 一个 ComfyUI IMAGE 批次，先输出选中的搜索图片，再按设置追加输入图片。批次为空时跳过此输出。 |
| `image_descriptions` | 按批次顺序编号的图片描述，使用回答语言。没有图片时为空字符串。 |
| `image_metadata_json` | 按批次顺序排列的 JSON 数组字符串，无图片时为 `[]`。每条包含从 0 开始的 `batch_index`、从 1 开始的 `candidate_id`、`description`、`title`、`page_url`、`image_url`、`original_url`、`thumbnail_url`、`used_thumbnail`、方向校正后的下载尺寸 `source_width`、`source_height` 和输出 `width`、`height`、`fit`。 |

## 配置

本地 Ollama 在关闭联网搜索或 T2T 直接使用 DuckDuckGo 时可跳过此步。其他配置可参考[示例](.env.example)，在 `__init__.py` 旁创建 `.env`。仅填写所需的值并重启 ComfyUI。

- `LIVE_SEARCH_OLLAMA_URL` 设置模型发现及默认推理的服务器地址，默认为 `http://127.0.0.1:11434`。单独更改工作流的 `base_url` 只影响推理。
- `SERPAPI_API_KEY` 在服务端设置。加载器的 `api_key` 用于模型提供商。
- 使用默认地址时，模型密钥按节点输入、环境变量、`.env`、[`api_config.json`](api_config_example.json) 的顺序读取。保存的密钥仅用于已配置的服务地址。避免在工作流或图片元数据中保存密钥。

## 常见问题与测试

- **Preview Image 验证失败，显示 “tuple index out of range”** — 更新后请重启 ComfyUI 服务并重新加载界面。工作流可能已经显示了新接口，而服务仍在运行旧版本。

- **“No connection adapters”** — 请清空 `127.0.0.1:11434` 这样的裸地址，或填写完整的 `http://127.0.0.1:11434`。仍兼容以 `/v1` 结尾的 Ollama 地址。
- **模型列表为空或不兼容** — 检查 Ollama 是否运行，刷新列表并确认当前模型支持输入类型。已保存的标签会保留。
- **SerpApi 超时** — Lens 和 DuckDuckGo 图片搜索最多等待 90 秒响应。重新运行前请查看账户记录。节点不会自动重试付费搜索。
- **DuckDuckGo 没有返回结果** — 验证页面可能表现为空结果。请稍后重试，或手动选择其他服务。文字搜索失败时不会自动更换搜索服务。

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

