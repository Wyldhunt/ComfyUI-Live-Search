"""Run with ComfyUI Python from the repository root using unittest discover -s tests."""
import asyncio
import base64
import importlib.util
import io
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import torch

spec = importlib.util.spec_from_file_location("live_search", Path(__file__).resolve().parents[1] / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
loader = package.api_loader
agent = package.search_agent
images = package.image_results
IMAGES = "SerpApi (DuckDuckGo Images)"
TREE_PLAN = '{"image_number":1,"query":"colorful tree bark"}'


def response(data):
    return Mock(status_code=200, json=lambda: data)


@patch.dict(os.environ, {"LIVE_SEARCH_OLLAMA_URL": "http://localhost:11434"})
class ChatTests(unittest.TestCase):
    def setUp(self):
        self.node = package.NODE_CLASS_MAPPINGS["LiveSearch_Chat"]()

    def test_chat_node_interface(self):
        fields = self.node.INPUT_TYPES()
        self.assertEqual(set(fields["required"]), {"model_config", "prompt"})
        self.assertEqual(set(fields["optional"]), {"image", "system_message"})
        self.assertEqual(fields["required"]["model_config"], loader.LiveSearch_API_Loader.RETURN_TYPES)
        self.assertEqual(fields["optional"]["image"][0], "IMAGE")
        for field in (fields["required"]["prompt"], fields["optional"]["system_message"]):
            self.assertEqual(field[0], "STRING")
            self.assertTrue(field[1]["multiline"])
            self.assertFalse(field[1]["dynamicPrompts"])
        self.assertEqual(self.node.RETURN_TYPES, ("STRING",))
        self.assertEqual(self.node.RETURN_NAMES, ("reply",))

    @patch.object(agent, "review_action", side_effect=AssertionError("Unexpected search review"))
    @patch.object(loader.requests.Session, "post")
    def test_text_chat_forwards_only_supplied_messages(self, post, review):
        config, = loader.LiveSearch_API_Loader().load_api(
            loader.OLLAMA, "text", "No VLM models available", seed=2**50, num_ctx=8192,
            temperature=0.25, max_tokens=300, reasoning_effort="off", keep_alive="1m")
        prompt = 'Keep {braces|and variables}.\nSecond line.'
        system = "Use short sentences.\nUse my exact names."
        for instructions in (system, "  "):
            post.reset_mock()
            post.side_effect = [response({"capabilities": ["completion"]}),
                                response({"message": {"content": "Reply", "thinking": "notes"}})]
            self.assertEqual(self.node.chat(config, prompt, system_message=instructions), ("Reply",))
            show, chat = post.call_args_list
            self.assertEqual(show.kwargs["json"], {"model": "text"})
            self.assertEqual(chat.args[0], "http://localhost:11434/api/chat")
            payload = chat.kwargs["json"]
            expected = [{"role": "user", "content": prompt}]
            if instructions.strip():
                expected.insert(0, {"role": "system", "content": instructions})
            self.assertEqual(payload["messages"], expected)
            self.assertEqual(payload["model"], "text")
            self.assertIs(payload["think"], False)
            self.assertEqual(payload["keep_alive"], "1m")
            self.assertEqual(payload["options"], dict(seed=2**50, num_ctx=8192, temperature=0.25, num_predict=300))
            self.assertNotIn("format", payload)
        self.assertNotIn("model", config)
        review.assert_not_called()

    @patch.object(loader.requests.Session, "post")
    def test_vision_chat_uses_whole_batch_and_vision_settings(self, post):
        config, = loader.LiveSearch_API_Loader().load_api(
            loader.OLLAMA, "text", "vision", reasoning_effort="off", vision_reasoning_effort="high")
        post.side_effect = [response({"capabilities": ["completion", "vision", "thinking"]}),
                            response({"message": {"content": "Black then white"}})]
        batch = torch.stack((torch.zeros(5, 6, 3), torch.ones(5, 6, 3)))
        self.assertEqual(self.node.chat(config, "Colors?", batch, "Be precise."), ("Black then white",))
        show, chat = post.call_args_list
        self.assertEqual(show.kwargs["json"], {"model": "vision"})
        payload = chat.kwargs["json"]
        self.assertEqual((payload["model"], payload["think"]), ("vision", "high"))
        system, user = payload["messages"]
        self.assertEqual(system, {"role": "system", "content": "Be precise."})
        self.assertEqual(user["content"], "Colors?")
        pixels = [images.Image.open(io.BytesIO(base64.b64decode(raw))).getpixel((0, 0)) for raw in user["images"]]
        self.assertEqual(pixels, [(0, 0, 0), (255, 255, 255)])

    @patch.object(loader.requests.Session, "post")
    def test_chat_rejects_bad_inputs_before_inference(self, post):
        config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "text", "No VLM models available")
        photo = torch.zeros(1, 8, 8, 3)
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.node.chat(config, " ")
        with self.assertRaisesRegex(ValueError, "TI2T"):
            self.node.chat(config, "Describe", photo)
        with self.assertRaisesRegex(ValueError, "API Key"):
            self.node.chat(dict(config, provider="OpenAI", api_key=""), "Hello")
        post.assert_not_called()
        post.return_value = response({"capabilities": ["completion"]})
        with self.assertRaisesRegex(ValueError, "vision"):
            self.node.chat(dict(config, ti2t_model="text"), "Describe", photo)
        post.assert_called_once()
        self.assertTrue(post.call_args.args[0].endswith("/api/show"))

    @patch.object(loader.requests.Session, "post")
    def test_chat_provider_errors_are_not_replies(self, post):
        config, = loader.LiveSearch_API_Loader().load_api(
            "Custom", "text", "vision", base_url="https://chat.test/v1", api_key="private-value")
        post.return_value = Mock(status_code=401, json=lambda: {"error": "Invalid private-value"})
        with self.assertRaisesRegex(package.llm_client.ModelRequestError, "HTTP 401") as failed:
            self.node.chat(config, "Hello")
        self.assertNotIn("private-value", str(failed.exception))
        post.return_value = response({"choices": [{"message": {"content": "Error: example text"}}]})
        self.assertEqual(self.node.chat(config, "Write an example error."), ("Error: example text",))
        post.return_value = response({"choices": [{"message": {"content": ""}}]})
        with self.assertRaisesRegex(package.llm_client.ModelRequestError, "Empty model answer"):
            self.node.chat(config, "Hello")
        # Research retains its existing string error interface.
        self.assertIn("Empty model answer", agent.LLMClient.chat_completion(dict(config, model="text"), []))

    @patch.object(loader.requests.Session, "post")
    def test_image_only_chat_without_system_message(self, post):
        config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "text", "vision")
        post.side_effect = [response({"capabilities": ["completion", "vision"]}),
                            response({"message": {"content": "Blue"}})]
        result = self.node.chat(config, "", torch.tensor([0., 0., 1.]).expand(1, 8, 8, 3))
        self.assertEqual(result, ("Blue",))
        user, = post.call_args.kwargs["json"]["messages"]
        self.assertEqual((user["role"], user["content"], len(user["images"])), ("user", "", 1))


class LiveSearchTests(unittest.TestCase):
    def setUp(self):
        checks = patch.object(agent, "check_ollama_model")
        checks.start()
        self.addCleanup(checks.stop)
        # Isolate research behavior. PolicyTests exercises the real review path.
        reviews = patch.object(agent, "review_action", return_value="")
        reviews.start()
        self.addCleanup(reviews.stop)
        self.config, = loader.LiveSearch_API_Loader().load_api(
            loader.OLLAMA, "text:tag", "vision:tag", base_url="http://127.0.0.1:11434/v1")
        self.node = agent.LiveSearch_Agent()

    @patch.object(agent.requests.Session, "get")
    def test_discovery(self, get):
        get.return_value = response({"models": [{"name": "Z:latest"}, {"model": "a:q4"}, {"name": "a:q4"}]})
        self.assertEqual(loader.installed_models(), ["a:q4", "Z:latest"])
        self.assertTrue(get.call_args.args[0].endswith("/api/tags"))
        self.assertIs(loader.LiveSearch_API_Loader.VALIDATE_INPUTS("a:q4", "Z:latest"), True)

    def test_use_comfy_input_cache(self):
        # Any forced change upstream invalidates the agent and all of its consumers.
        for name, cls in package.NODE_CLASS_MAPPINGS.items():
            with self.subTest(node=name):
                self.assertFalse(hasattr(cls, "IS_CHANGED"))
                self.assertFalse(getattr(cls, "OUTPUT_NODE", False))

    def test_validate_linked_loader_inputs(self):
        cls = loader.LiveSearch_API_Loader
        inputs = cls.INPUT_TYPES()
        fields = {**inputs["required"], **inputs["optional"]}
        valid = dict(t2t_model="custom:tag", ti2t_model="vision", reasoning_effort="high",
                     vision_reasoning_effort="inherit")
        self.assertIs(cls.VALIDATE_INPUTS(), True)
        for name in valid:
            with self.subTest(name=name):
                kind, spec = fields[name]
                self.assertEqual(kind, "COMBO")
                self.assertIn(spec["default"], spec["options"])
                linked = {**valid, name: None}
                self.assertIs(cls.VALIDATE_INPUTS(**linked), True)
                invalid = {**valid, name: " "}
                self.assertIn(name, cls.VALIDATE_INPUTS(**invalid))
                for resolved in (linked, invalid):
                    with self.assertRaisesRegex(ValueError, name):
                        cls().load_api(loader.OLLAMA, **resolved)

    def test_urls(self):
        for suffix in ("", "/v1/", "/api/chat", "/api", "/v1/chat/completions", "/api/show"):
            self.assertEqual(loader.ollama_root("http://localhost:11434" + suffix), "http://localhost:11434")
        for invalid in ("file:///test", "http://secret@localhost", "https://host/api?key=secret"):
            with self.assertRaises(ValueError):
                loader.ollama_root(invalid)

    @patch.object(loader.config_manager, "get_api_key", return_value="stored")
    def test_alternate_host_has_no_stored_secrets(self, key):
        config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "t", "v", base_url="https://other.test/v1")
        self.assertEqual(config["api_key"], "")
        key.assert_not_called()

    @patch.object(agent.requests.Session, "post")
    @patch.object(agent, "DDGS")
    @patch.object(agent.SearchTool, "fetch_url_content", return_value="")
    @patch.object(agent.SearchTool, "search_lens", return_value=[
        {"url": "https://a.test/lens", "title": "Rainbow gum", "summary": "Bark match"}])
    def test_image_search(self, lens, fetch, ddgs, post):
        post.side_effect = [response({"message": {"content": TREE_PLAN}}),
                            response({"message": {"content": "rainbow eucalyptus"}}),
                            response({"message": {"content": "Answer [1]"}})]
        search = ddgs.return_value.__enter__.return_value.text
        search.return_value = [{"href": "https://example.org/tree", "body": "Tree snippet"}] * 2
        settings, = package.LiveSearch_Settings().load_settings("TI2T", True, 3, "English", True)
        result = self.node.process_search("Identify", self.config, settings, torch.zeros(1, 4, 5, 3), "Botanist")
        self.assertEqual(result[:3], ("Answer [1]", "https://a.test/lens\nhttps://example.org/tree", "rainbow eucalyptus"))
        search.assert_called_once_with("rainbow eucalyptus", backend="duckduckgo", max_results=3, safesearch="moderate")
        lens.assert_called_once()
        first = post.call_args_list[1].kwargs["json"]["messages"][-1]["content"]
        self.assertIn("Rainbow gum", first)
        self.assertIn("Bark match", first)
        fetch.assert_called_once()
        for call in post.call_args_list:
            self.assertEqual(call.args[0], "http://127.0.0.1:11434/api/chat")
            payload = call.kwargs["json"]
            self.assertEqual(payload["model"], self.config["ti2t_model"])
            self.assertTrue(payload["messages"][1]["images"][0].startswith("iVBOR"))
        question = payload["messages"][1]["content"]
        self.assertIn("Tree snippet", question)
        self.assertIn("Bark match", question)
        self.assertIn("general research agent", payload["messages"][0]["content"])
        self.assertLess(question.index("Tree snippet"), question.index("Question: Identify"))
        self.assertIn("Separate image observations", question)
        self.assertIn("Botanist", question)
        self.assertNotIn("Botanist", payload["messages"][0]["content"])
        self.assertIn("very high confidence", payload["messages"][0]["content"])
        self.assertIn("unverified by this search", payload["messages"][0]["content"])

    @patch.object(agent.LLMClient, "chat_completion", return_value="Answer")
    @patch.object(agent.SearchTool, "fetch_url_content", side_effect=["", "Page two", "Page three"])
    @patch.object(agent.SearchTool, "search_serpapi")
    def test_image_results_use_remaining_links_once(self, serp, fetch, chat):
        serp.return_value = [{"title": "Tree", "url": f"https://example.org/{i}", "summary": ""}
                             for i in range(5)]
        answer, sources, query, image, descriptions, metadata = self.node.process_search("tree", self.config, {
            "search_backend": "SerpApi (DuckDuckGo Images)", "num_results": 2,
        })
        self.assertEqual(sources, "https://example.org/1\nhttps://example.org/2")
        self.assertTrue(answer.endswith("Answer"))
        self.assertIn("No usable image downloads", answer)
        self.assertEqual(query, "tree")
        self.assertFalse(torch.is_tensor(image))
        self.assertEqual((descriptions, metadata), ("", "[]"))
        self.assertEqual(fetch.call_count, 3)
        serp.assert_called_once()
        self.assertIn("[2] Tree", chat.call_args.args[1][1]["content"])
        self.assertIn("Separate cited web findings", chat.call_args.args[1][1]["content"])

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="Independent description")
    @patch.object(images, "_download")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.requests.Session, "post")
    def test_ranked_image_batch_and_source_order(self, post, lens, search, download, fetch):
        self.assertEqual(self.node.RETURN_NAMES, ("answer", "source_urls", "optimized_prompt", "image",
                                                 "image_descriptions", "image_metadata_json"))
        self.assertEqual(self.node.RETURN_TYPES, ("STRING", "STRING", "STRING", "IMAGE", "STRING", "STRING"))
        lens.return_value = [{"url": "https://a.test/match", "title": "Rainbow eucalyptus"}]
        search.return_value = [{"title": "Bark", "url": "https://a.test/page", "summary": "Details",
                                "original": f"https://img.test/{i}.png"} for i in range(3)]
        download.side_effect = [images.Image.new("RGB", size, color) for size, color in
                                [((120, 60), "red"), ((40, 40), "white"), ((60, 120), "blue")]]
        chosen = [{"id": n, "description": text} for n, text in [(3, "Blue"), (1, "Red"), (3, "Duplicate")]]
        post.side_effect = [response({"message": {"content": '{"image_number":2,"query":"tree trunk"}'}}),
                            response({"message": {"content": "eucalyptus"}}),
                            response({"message": {"content": json.dumps({"answer": "Tree [1] [2]", "selected": chosen})}})]
        answer, sources, query, batch, descriptions, metadata = self.node.process_search("Find this tree", self.config, {
            "mode": "TI2T", "search_backend": IMAGES, "image_megapixels": 0,
        }, torch.ones(2, 5, 6, 3))
        self.assertEqual((answer, query), ("Tree [1] [2]", "eucalyptus"))
        self.assertEqual(sources.splitlines(), ["https://a.test/match", "https://a.test/page",
                                                "https://img.test/2.png", "https://img.test/0.png"])
        fetch.assert_called_once()
        self.assertEqual(batch.shape, (2, 120, 120, 3))
        self.assertEqual(batch.dtype, torch.float32)
        self.assertEqual(batch[:, 60, 60].tolist(), [[0, 0, 1], [1, 0, 0]])
        self.assertEqual(batch[0, 60, 0].tolist(), [0, 0, 0])
        self.assertEqual(descriptions, "1. Blue\n2. Red")
        rows = json.loads(metadata)
        self.assertEqual([(r["batch_index"], r["candidate_id"], r["description"]) for r in rows],
                         [(0, 3, "Blue"), (1, 1, "Red")])
        self.assertEqual([r["image_url"] for r in rows], sources.splitlines()[-2:])
        plan, first, last = [c.kwargs["json"] for c in post.call_args_list]
        self.assertEqual(plan["format"]["required"], ["image_number", "query"])
        self.assertIn("input image 2 only", last["messages"][0]["content"])
        self.assertIn("only on the original inputs", last["messages"][0]["content"])
        self.assertNotIn("format", first)
        self.assertEqual(last["format"]["required"], ["selected", "answer"])
        user = last["messages"][-1]
        self.assertEqual(user["images"][:2], first["messages"][-1]["images"])
        self.assertEqual(len(user["images"]), 5)
        for detail in ("Rainbow eucalyptus", "Independent description", "Candidate 1 (attachment 3)"):
            self.assertIn(detail, user["content"])

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="")
    @patch.object(images, "_download", return_value=images.Image.new("RGB", (64, 32), "red"))
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_pass_through_appends_all_inputs_after_selected_images(self, chat, search, download, fetch):
        search.return_value = [{"url": "https://page.test/", "title": "Tree", "summary": "",
                                "original": "https://img.test/tree.jpg"}]
        chat.return_value = '{"answer":"Tree","selected":[{"id":1,"description":"Red"}]}'
        inputs = torch.stack([torch.full((8, 8, 3), v) for v in (0.12345, 0.75)])
        original = inputs.clone()
        cls = package.LiveSearch_Settings
        fields = cls.INPUT_TYPES()["optional"]
        self.assertEqual(list(fields)[-1], "pass_through_images")
        kind, spec = fields["pass_through_images"]
        self.assertEqual((kind, spec["default"]), ("BOOLEAN", False))
        args = ("T2T", True, 1, "English", False)
        options = dict(search_backend=IMAGES, image_megapixels=0, max_output_images=1)
        default, = cls().load_settings(*args, **options)
        enabled, = cls().load_settings(*args, **options, pass_through_images=True)
        baseline = self.node.process_search("tree", self.config, default, inputs)
        mixed = self.node.process_search("tree", self.config, enabled, inputs)
        self.assertEqual(mixed[:3] + mixed[4:], baseline[:3] + baseline[4:])
        self.assertEqual(json.loads(mixed[5])[0]["batch_index"], 0)
        self.assertEqual(baseline[3].shape, (1, 32, 64, 3))
        self.assertEqual(mixed[3].shape, (3, 32, 64, 3))
        self.assertTrue(torch.equal(mixed[3][:1], baseline[3]))
        self.assertFalse(mixed[3][1:, :, :16].any())
        torch.testing.assert_close(mixed[3][1:, 16, 32], inputs[:, 0, 0])
        self.assertTrue(torch.equal(inputs, original))
        self.assertEqual((chat.call_count, search.call_count), (2, 2))
        self.assertEqual(chat.call_args_list[0], chat.call_args_list[1])
        self.assertEqual(search.call_args_list[0], search.call_args_list[1])
        no_inputs = self.node.process_search("tree", self.config, enabled)
        self.assertTrue(torch.equal(no_inputs[3], baseline[3]))
        chat.return_value = '{"answer":"No match","selected":[]}'
        empty = self.node.process_search("tree", self.config, enabled, inputs)
        self.assertIs(empty[3], inputs)
        self.assertEqual(empty[4:], ("", "[]"))

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="")
    @patch.object(agent.SearchTool, "search_duckduckgo", return_value=[])
    @patch.object(agent.LLMClient, "chat_completion", return_value="Answer")
    def test_pass_through_offline_text_and_no_hits(self, chat, search, fetch):
        inputs = torch.rand(2, 11, 17, 3)
        offline = dict(enable_web_search=False, mode="TI2T")
        self.assertFalse(torch.is_tensor(self.node.process_search("tree", self.config, offline, inputs)[3]))
        passed = self.node.process_search("tree", self.config, dict(offline, pass_through_images=True), inputs)
        self.assertIs(passed[3], inputs)
        search.assert_not_called()
        settings = dict(pass_through_images=True)
        empty = self.node.process_search("tree", self.config, settings, inputs)
        self.assertIs(empty[3], inputs)
        self.assertIn("No usable search results", empty[0])
        search.return_value = [{"url": "https://page.test/", "title": "Tree", "summary": "Text"}]
        text = self.node.process_search("tree", self.config, settings, inputs)
        self.assertEqual(text[:3], ("Answer", "https://page.test/", "tree"))
        self.assertIs(text[3], inputs)
        self.assertFalse(torch.is_tensor(self.node.process_search("tree", self.config, settings)[3]))

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="")
    @patch.object(images, "_download", return_value=images.Image.new("RGB", (100, 50)))
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_text_query_uses_vision_slot_with_no_readable_pages(self, chat, lens, search, download, fetch):
        search.return_value = [{"url": "https://a.test/tree", "summary": "", "title": "Tree",
                                "original": "https://img.test/tree.jpg"}]
        chat.side_effect = ["tree", '{"answer":"Tree","selected":[{"id":1,"description":"A tree"}]}']
        answer, urls, _, batch, _, _ = self.node.process_search("tree", self.config, {
            "mode": "T2T", "search_backend": IMAGES, "optimize_query": True, "image_megapixels": 0,
        })
        self.assertEqual((answer, urls), ("Tree", "https://img.test/tree.jpg"))
        self.assertEqual(batch.shape, (1, 50, 100, 3))
        lens.assert_not_called()
        self.assertEqual([c.args[0]["model"] for c in chat.call_args_list], ["text:tag", "vision:tag"])
        search.reset_mock()
        with self.assertRaisesRegex(ValueError, "vision model"):
            self.node.process_search("test", dict(self.config, ti2t_model="No VLM models available"),
                                     {"search_backend": IMAGES})
        search.assert_not_called()

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="Tree")
    @patch.object(images, "_download", return_value=images.Image.new("RGB", (64, 64)))
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_none_or_invalid_selections_never_substitute_images(self, chat, search, download, fetch):
        search.return_value = [{"url": "https://a.test/tree", "summary": "", "title": "Tree",
                                "original": "https://img.test/tree.jpg"}]
        for choice in ([], [0], [1], [True], ["https://other.test"], [{"id": True, "description": "Tree"}],
                       [{"id": 1}], [{"id": 1, "description": ""}], [{"id": 2, "description": "Tree"}], "malformed"):
            chat.return_value = (choice if isinstance(choice, str)
                                 else json.dumps({"answer": "Tree", "selected": choice}))
            _, sources, _, batch, desc, metadata = self.node.process_search("test", self.config, {"search_backend": IMAGES})
            self.assertEqual(sources, "https://a.test/tree")
            self.assertEqual((desc, metadata), ("", "[]"))
            self.assertFalse(torch.is_tensor(batch))
        self.assertEqual(download.call_count, 10)

    def test_settings_migrate_legacy_lens_backend(self):
        cls = package.LiveSearch_Settings
        legacy = "SerpApi (Google Lens + DuckDuckGo Light)"
        kind, spec = cls.INPUT_TYPES()["optional"]["search_backend"]
        self.assertEqual(kind, "COMBO")
        choices = spec["options"]
        self.assertEqual(choices, [agent.DIRECT, *agent.SERPAPI_ENGINES])
        self.assertNotIn(legacy, choices)
        self.assertIs(cls.VALIDATE_INPUTS(), True)
        self.assertIs(cls.VALIDATE_INPUTS(None), True)
        self.assertIs(cls.VALIDATE_INPUTS(legacy), True)
        self.assertIn("backend", cls.VALIDATE_INPUTS("bogus"))
        for value in (None, "bogus"):
            with self.assertRaisesRegex(ValueError, "backend"):
                cls().load_settings("TI2T", True, 3, "English", True, search_backend=value)
        for mode in ("T2T", "TI2T"):
            settings, = cls().load_settings(mode, True, 3, "English", True, search_backend=legacy)
            self.assertEqual(settings["search_backend"], "SerpApi (DuckDuckGo Light)")
            self.assertEqual(settings["mode"], mode)

    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.SearchTool, "fetch_url_content", return_value="Independent page evidence")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_lens_then_selected_backend(self, chat, fetch, search, lens):
        lens.return_value = [{"title": "Cheiracanthium mildei", "summary": "Tentative match",
                              "url": "https://a.test/visual"}]
        search.return_value = [{"title": "Spider", "summary": "Search evidence", "url": "https://b.test/id"}]
        for backend, engine in agent.SERPAPI_ENGINES.items():
            with self.subTest(backend=backend):
                chat.side_effect = ['{"image_number":2,"query":"pale spider"}',
                                    "Cheiracanthium mildei identification", "A possible match [1] [2]"]
                result = self.node.process_search("What is this spider?", self.config, {
                    "mode": "TI2T", "search_backend": backend, "optimize_query": False, "num_results": 2,
                }, torch.ones(2, 4, 4, 3))
                lens.assert_called_once()
                search.assert_called_once_with(backend, result[2], 5 if engine == "duckduckgo_images" else 2, None,
                                               options={})
                self.assertEqual(result[1], "https://a.test/visual\nhttps://b.test/id")
                plan, first, last = [c.args[1] for c in chat.call_args_list]
                self.assertEqual(plan[1]["content"][0]["text"], "What is this spider?")
                self.assertIn("input image 2", first[1]["content"][0]["text"])
                self.assertIn("input image 2", last[1]["content"][0]["text"])
                self.assertTrue(first[1]["content"][0]["text"].startswith("What is this spider?"))
                self.assertIn("Cheiracanthium mildei", first[1]["content"][0]["text"])
                self.assertIn("general research agent", last[0]["content"])
                for clue in ("Cheiracanthium mildei", "Tentative match", "Independent page evidence",
                             "Search evidence", "What is this spider?"):
                    self.assertIn(clue, last[1]["content"][0]["text"])
                for mock in (lens, search, chat):
                    mock.reset_mock()

    @patch.object(agent.SearchTool, "search_lens")
    def test_invalid_backend_before_lens(self, lens):
        with self.assertRaisesRegex(ValueError, "backend"):
            self.node.process_search("test", self.config, {"mode": "TI2T", "search_backend": "unknown"},
                                     torch.zeros(1, 4, 4, 3))
        lens.assert_not_called()

    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.requests.Session, "post")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent, "DDGS")
    @patch.object(agent, "Nominatim")
    @patch.object(agent.requests, "get")
    def test_offline(self, get, locator, ddgs, serp, post, lens):
        post.return_value = response({"message": {"content": "Direct"}})
        for mode in ("TI2T", "T2T"):
            settings = {"enable_web_search": False, "mode": mode, "proxy": "http://proxy",
                        "search_backend": package.search_settings.LIGHT}
            result = self.node.process_search("weather 42, -83", self.config, settings, torch.ones(2, 2, 2, 3))
            self.assertEqual(result[:2], ("Direct", ""))
            self.assertIsNone(post.call_args.kwargs["proxies"])
            payload = post.call_args.kwargs["json"]
            self.assertEqual(len(payload["messages"][1]["images"]), 2)
            self.assertIn("general research agent", payload["messages"][0]["content"])
            self.assertIn("Web search is disabled", payload["messages"][0]["content"])
            self.assertEqual(payload["model"], self.config[mode.lower() + "_model"])
        for mock in (get, locator, ddgs, serp, lens):
            mock.assert_not_called()
        self.assertEqual(post.call_count, 2)

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.requests.Session, "post")
    @patch.object(agent.SearchTool, "search_lens")
    def test_lens_batch_and_citations(self, lens, post, search, fetch):
        events = Mock()
        for name, child in (("lens", lens), ("model", post), ("search", search)):
            events.attach_mock(child, name)
        lens.return_value = [{"url": "https://a.test/", "title": "Rainbow gum"}]
        post.side_effect = [response({"message": {"content": '{"image_number":3,"query":"striped tree"}'}}),
                            response({"message": {"content": "eucalyptus bark"}}),
                            response({"message": {"content": "Final [1] [2]"}})]
        search.return_value = [{"url": "https://a.test/", "title": "Gum", "summary": "Tree"},
                               {"url": "https://b.test/", "title": "Bark", "summary": "Multicolored"}]
        batch = torch.stack([torch.full((5, 6, 3), x) for x in (0.0, 0.5, 1.0)])
        settings, = package.LiveSearch_Settings().load_settings(
            "TI2T", True, 3, "English", False, search_backend=package.search_settings.LIGHT,
            lens_type="all", lens_country="US", lens_query="old workflow text")
        self.assertNotIn("lens_query", settings)
        self.assertNotIn("lens_query", package.LiveSearch_Settings.INPUT_TYPES()["optional"])
        result = self.node.process_search("Identify", self.config, settings, batch)
        self.assertEqual(result[:3], ("Final [1] [2]", "https://a.test/\nhttps://b.test/", "eucalyptus bark"))
        self.assertEqual([call[0] for call in events.mock_calls], ["model", "lens", "model", "search", "model"])
        search.assert_called_once_with(package.search_settings.LIGHT, "eucalyptus bark", 3, None, options={})
        plan, first, last = [c.kwargs["json"]["messages"][1] for c in post.call_args_list]
        self.assertEqual(plan["content"], "Identify")
        self.assertEqual(plan["images"], first["images"])
        self.assertEqual(first["images"], last["images"])
        self.assertEqual([agent.Image.open(io.BytesIO(base64.b64decode(x))).getpixel((0, 0))[0]
                          for x in first["images"]], [0, 127, 255])
        lens.assert_called_once_with(first["images"][2], 3, None,
                                     options={"type": "all", "country": "us", "q": "striped tree"})
        self.assertIn("input image 3", first["content"])
        self.assertIn("input image 3", last["content"])
        self.assertLess(first["content"].index("Identify"), first["content"].index("Rainbow gum"))
        self.assertNotIn("https://", first["content"])
        for text in ("Identify", "Rainbow gum", "[1] Gum", "[2] Bark", "Multicolored"):
            self.assertIn(text, last["content"])

    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.SearchTool, "search_serpapi", return_value=[])
    @patch.object(agent.requests.Session, "post")
    def test_t2t_never_uploads(self, post, search, lens):
        post.return_value = response({"message": {"content": "tree"}})
        self.node.process_search("test", self.config, {"mode": "T2T", "search_backend": package.search_settings.LIGHT,
                                 "optimize_query": True}, torch.ones(2, 2, 3, 3))
        lens.assert_not_called()
        post.assert_called_once()
        search.assert_called_once_with(package.search_settings.LIGHT, "tree", 3, None, options={})
        self.assertEqual(len(post.call_args.kwargs["json"]["messages"][1]["images"]), 2)

    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_reverse_failure_and_partial_results(self, chat, search, lens):
        settings = {"mode": "TI2T", "search_backend": package.search_settings.LIGHT}
        args = ("test", self.config, settings, torch.ones(1, 2, 2, 3))
        lens.side_effect = RuntimeError("limit reached")
        chat.return_value = TREE_PLAN
        self.assertIn("limit reached", self.node.process_search(*args)[0])
        search.assert_not_called()
        chat.assert_called_once()
        lens.side_effect = None
        lens.return_value = [{"url": "https://a.test/", "title": "Match"}]
        chat.side_effect = [TREE_PLAN, "<think>unfinished", TREE_PLAN, "keywords", "Partial",
                            TREE_PLAN, "different query"]
        self.assertIn("No text search", self.node.process_search(*args)[0])
        search.assert_not_called()
        search.side_effect = RuntimeError("limit reached")
        answer, sources, *_ = self.node.process_search(*args)
        self.assertIn("limit reached", answer)
        self.assertIn("Partial", answer)
        self.assertEqual(sources, "https://a.test/")
        lens.return_value = []
        search.side_effect = None
        search.return_value = []
        self.assertIn("no usable visual matches", self.node.process_search(*args)[0])

    @patch.object(agent.SearchTool, "search_lens", side_effect=RuntimeError("test stop"))
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_model_credentials_checked_before_upload(self, chat, search, lens):
        settings = {"mode": "TI2T", "search_backend": package.search_settings.LIGHT}
        for provider in ("OpenAI", "Anthropic (Claude)"):
            config = dict(self.config, provider=provider, api_key=" ")
            answer = self.node.process_search("test", config, settings, torch.zeros(1, 3, 3, 3))
            self.assertEqual(answer[:3], ("Error: API Key is missing.", "", ""))
        lens.assert_not_called()
        search.assert_not_called()
        chat.assert_not_called()
        chat.return_value = TREE_PLAN
        for provider in (loader.OLLAMA, "Custom"):
            config = dict(self.config, provider=provider, api_key="")
            answer = self.node.process_search("test", config, settings, torch.zeros(1, 3, 3, 3))
            self.assertIn("test stop", answer[0])
        self.assertEqual(lens.call_count, 2)

    @patch.object(agent.requests.Session, "post")
    def test_anthropic_payload(self, post):
        post.return_value = response({"content": [{"type": "text", "text": "OK"}]})
        config = dict(self.config, provider="Anthropic (Claude)", api_key="test",
                      base_url="https://api.anthropic.com/v1", temperature=0.25)
        for model, temp in (("claude-sonnet-4-5", 0.25), ("claude-opus-4-1-20250805", 0.25),
                            ("claude-haiku-4-5", 0.25), ("claude-sonnet-4-6", 0.25),
                            ("claude-opus-4-7", None), ("claude-mythos-preview", None)):
            messages = agent.build_messages("Role", "Question", ["encoded"])
            self.assertEqual(agent.LLMClient.chat_completion(dict(config, model=model), messages), "OK")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["system"], "Role")
            self.assertEqual(payload.get("temperature"), temp)
            self.assertEqual(payload["messages"][0]["content"][1]["source"]["data"], "encoded")
            self.assertEqual(post.call_args.kwargs["headers"]["anthropic-version"], "2023-06-01")

    @patch.object(agent.socket, "getaddrinfo")
    def test_validated_fallback_without_new_dns_lookup(self, resolve):
        resolve.return_value = [(0, 0, 0, "", (ip, 443)) for ip in
                                ("2001:4860:4860::8888", "2001:4860:4860::8888", "8.8.8.8")]
        with agent.requests.Session() as session:
            success = object()
            session.get = Mock(side_effect=[agent.requests.ConnectTimeout(), success])
            result = agent.SearchTool._get_page(session, "https://example.org/tree", 10, None)
            self.assertIs(result, success)
            resolve.assert_called_once()
            self.assertEqual([c.args[0] for c in session.get.call_args_list],
                             ["https://[2001:4860:4860::8888]/tree", "https://8.8.8.8/tree"])
            for call in session.get.call_args_list:
                self.assertEqual(call.kwargs["headers"]["Host"], "example.org")
                self.assertFalse(call.kwargs["allow_redirects"])
            pool = session.get_adapter("https://8.8.8.8/").poolmanager.connection_pool_kw
            self.assertEqual(pool["server_hostname"], "example.org")
            self.assertEqual(pool["assert_hostname"], "example.org")
            resolve.return_value.append((0, 0, 0, "", ("127.0.0.1", 443)))
            with self.assertRaises(ValueError):
                agent.SearchTool._get_page(session, "https://example.org/tree", 10, None)
            self.assertEqual(session.get.call_count, 2)

    @patch.object(agent.requests.Session, "get")
    @patch.object(agent.socket, "getaddrinfo")
    def test_redirect(self, resolve, get):
        resolve.side_effect = [[(0, 0, 0, "", (ip, 80))] for ip in ("8.8.8.8", "127.0.0.1")]
        get.return_value.__enter__.return_value.headers = {"Location": "http://localhost/"}
        self.assertEqual(agent.SearchTool.fetch_url_content("https://example.org"), "")
        get.assert_called_once()
        self.assertEqual(get.call_args.args[0], "https://8.8.8.8/")
        self.assertEqual(get.call_args.kwargs["headers"]["Host"], "example.org")
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

    @patch.object(agent.requests.Session, "get")
    @patch.object(agent.socket, "getaddrinfo")
    def test_extract(self, resolve, get):
        resolve.return_value = [(0, 0, 0, "", ("8.8.8.8", 443))]
        page = get.return_value.__enter__.return_value
        page.is_redirect = False
        page.status_code = 200
        page.headers = {"Content-Type": "text/html; charset=UTF-8"}
        page.iter_content.return_value = [b"<nav>Skip</nav><main>Tree<script>ignored</script> bark</main>"]
        self.assertEqual(agent.SearchTool.fetch_url_content("https://example.org/tree"), "Tree bark")
        page.status_code = 202
        self.assertEqual(agent.SearchTool.fetch_url_content("https://example.org/tree"), "")
        resolve.return_value.append((0, 0, 0, "", ("::1", 443)))
        self.assertFalse(agent.SearchTool.public_url("https://example.org"))

    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_failed_optimization_never_sends_raw_prompt(self, chat, search):
        for answer in ("Error: Empty Ollama answer.", "<think>partial", "one\ntwo", ""):
            chat.return_value = answer
            result = self.node.process_search("private", self.config, {
                "optimize_query": True, "search_backend": "SerpApi (DuckDuckGo Light)",
            })
            self.assertIn("No search was sent", result[0])
            self.assertEqual(result[1:3], ("", ""))
        search.assert_not_called()

    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(agent, "DDGS")
    def test_old_workflow_does_not_use_credits(self, ddgs, serp):
        ddgs.return_value.__enter__.return_value.text.side_effect = RuntimeError("No results found.")
        settings, = package.LiveSearch_Settings().load_settings("T2T", True, 3, "English", False, "")
        answer, *_ = self.node.process_search("tree", self.config, settings)
        self.assertIn("verification", answer)
        serp.assert_not_called()

    @patch.object(agent.SearchTool, "search_duckduckgo", return_value=[])
    def test_empty(self, search):
        result = self.node.process_search("trees", self.config, {"optimize_query": False})
        self.assertIn("No usable", result[0])
        with self.assertRaises(ValueError):
            self.node.process_search("image", self.config, {"mode": "TI2T"})

    @patch.object(agent.SearchTool, "fetch_url_content", return_value="Bark")
    @patch.object(agent.SearchTool, "search_serpapi")
    @patch.object(images, "_download")
    @patch.object(agent.LLMClient, "chat_completion")
    def test_independent_candidate_count_ceiling_and_descriptions(self, chat, download, search, fetch):
        search.return_value = [{"url": f"https://a.test/{i}", "summary": "", "title": "Tree",
                                "thumbnail": f"https://thumb.test/{i}"} for i in range(6)]
        download.side_effect = lambda deadline, url, *args: images.Image.new("RGB", (80, 40), (int(url[-1]), 0, 0))
        settings, = package.LiveSearch_Settings().load_settings(
            "T2T", True, 1, "English", False, search_backend=IMAGES, image_candidates=5,
            max_output_images=2, image_megapixels=0.5, image_type="photo", hide_ai_images=True)
        for ids, expected in [([4, 4, 1, 3], [4, 1]), ([2], [2]), ([], [])]:
            chat.return_value = json.dumps({"answer": "OK", "selected": [
                {"id": i, "description": f"Tree {i} 树"} for i in ids]})
            _, sources, _, batch, descriptions, data = self.node.process_search("trees", self.config, settings)
            search.assert_called_with(IMAGES, "trees", 8, None, options={"image_type": "photo", "hide_ai_images": "true"})
            schema = chat.call_args.args[0]["response_schema"]["properties"]["selected"]
            self.assertEqual((schema["minItems"], schema["maxItems"]), (0, 2))
            self.assertEqual(schema["items"]["properties"]["id"]["maximum"], 5)
            self.assertEqual(len(chat.call_args.args[1][1]["content"]), 6)
            rows = json.loads(data)
            self.assertEqual([r["candidate_id"] for r in rows], expected)
            self.assertEqual([r["image_url"] for r in rows], sources.splitlines()[1:])
            self.assertTrue(all(r["used_thumbnail"] for r in rows))
            if expected:
                self.assertEqual(batch.shape, (len(expected), 512, 1024, 3))
                self.assertEqual(descriptions.splitlines(), [f"{i}. Tree {v} 树" for i, v in enumerate(expected, 1)])
            else:
                self.assertFalse(torch.is_tensor(batch))
                self.assertEqual(descriptions, "")
        self.assertEqual(fetch.call_count, 3)

    def test_inline_thinking_from_custom_templates(self):
        extract = agent.LLMClient._ollama_answer
        for prefix in ("<think>scratch</think>", "scratch\n</think>", "scratch\r\n</think>\r\n"):
            self.assertEqual(extract({"content": prefix + "\nAnswer"}), "Answer")
        with self.assertRaisesRegex(package.llm_client.ModelRequestError, "stopped before the answer"):
            extract({"content": "<think>unfinished"})
        self.assertEqual(extract({"content": "scratch.</think>Answer"}), "Answer")
        self.assertEqual(extract({"content": "The marker is </think>."}), "The marker is </think>.")
        self.assertEqual(extract({"content": '{"answer":"</think>"}'}), '{"answer":"</think>"}')

    @patch.object(agent.requests.Session, "post")
    def test_new_loader_defaults_reach_ollama(self, post):
        cls = loader.LiveSearch_API_Loader
        fields = cls.INPUT_TYPES()
        required, optional = fields["required"], fields["optional"]
        self.assertEqual(required["provider"][1]["default"], loader.OLLAMA)
        self.assertEqual(required["t2t_model"][1]["default"], "No T2T models available")
        self.assertEqual(required["ti2t_model"][1]["default"], "No VLM models available")
        expected = dict(top_k=40, top_p=0.9, min_p=0.0, repeat_penalty=1.0, repeat_last_n=64,
                        presence_penalty=0.0, frequency_penalty=0.0)
        defaults = {k: spec["default"] for k, (_, spec) in optional.items() if spec.get("live_search_sampler")}
        self.assertEqual(defaults, expected)
        for name, value in defaults.items():
            spec = optional[name][1]
            self.assertLessEqual(spec["min"], value)
            self.assertLessEqual(value, spec["max"])
            self.assertEqual(spec["min"], -2 if name in ("presence_penalty", "frequency_penalty") else 0)
        config, = cls().load_api(loader.OLLAMA, "text", "vision", **defaults)
        post.return_value = response({"message": {"content": "Answer"}})
        self.node.process_search("question", config, {"enable_web_search": False})
        self.assertEqual(post.call_args.kwargs["json"]["options"], dict(expected, temperature=0.7, num_predict=2048))
        custom, = cls().load_api("Custom", "text", "vision", base_url="https://chat.test", **defaults)
        self.assertNotIn("ollama_options", custom)

    def test_sampler_legacy_api_and_linked_values(self):
        cls = loader.LiveSearch_API_Loader
        old = dict(top_k=-1, top_p=-1, min_p=-1, repeat_penalty=-1, repeat_last_n=-1,
                   presence_penalty=-3, frequency_penalty=-3)
        self.assertIs(cls.VALIDATE_INPUTS(**old), True)
        config, = cls().load_api(loader.OLLAMA, "text", "vision", **old)
        self.assertEqual(config["ollama_options"], {})
        custom = dict(old, top_k=0, repeat_last_n=0, presence_penalty=-2, frequency_penalty=-1)
        config, = cls().load_api(loader.OLLAMA, "text", "vision", **custom)
        self.assertEqual(config["ollama_options"], dict(top_k=0, repeat_last_n=0, presence_penalty=-2, frequency_penalty=-1))
        self.assertIs(cls.VALIDATE_INPUTS(top_k=None, top_p=None), True)
        for key, value in (("top_k", 1.5), ("top_p", float("nan")), ("min_p", 2),
                           ("repeat_penalty", float("inf")), ("repeat_last_n", -2),
                           ("presence_penalty", -4), ("frequency_penalty", True)):
            with self.subTest(key=key):
                self.assertIn(key, cls.VALIDATE_INPUTS(**{key: value}))
                with self.assertRaisesRegex(ValueError, key):
                    cls().load_api(loader.OLLAMA, "text", "vision", **{key: value})

    @patch.object(agent.requests.Session, "post")
    def test_native_sampling_and_thinking(self, post):
        post.return_value = response({"message": {"content": "Direct", "thinking": "hidden"}})
        config, = loader.LiveSearch_API_Loader().load_api(
            loader.OLLAMA, "text", "vision", seed=0, num_ctx=65536, keep_alive="15m", top_k=20,
            top_p=0.8, min_p=0, repeat_penalty=1.1, repeat_last_n=64, presence_penalty=-1.5,
            frequency_penalty=0, reasoning_effort="xhigh", vision_reasoning_effort="off")
        for mode, think in (("T2T", "xhigh"), ("TI2T", False)):
            result = self.node.process_search("test", config, {"mode": mode, "enable_web_search": False},
                                              torch.ones(1, 4, 5, 3))
            self.assertEqual(result[0], "Direct")
            self.assertEqual(result[4:], ("", "[]"))
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["think"], think)
            self.assertEqual(payload["keep_alive"], "15m")
            self.assertNotIn("reasoning_effort", payload)
            self.assertEqual(payload["options"], {"num_ctx": 65536, "seed": 0, "top_k": 20, "top_p": 0.8,
                             "min_p": 0, "repeat_penalty": 1.1, "repeat_last_n": 64, "presence_penalty": -1.5,
                             "frequency_penalty": 0, "temperature": 0.7, "num_predict": 2048})
        self.node.process_search("test", self.config, {"enable_web_search": False})
        payload = post.call_args.kwargs["json"]
        self.assertFalse({"think", "keep_alive"} & payload.keys())
        self.assertEqual(payload["options"], {"temperature": 0.7, "num_predict": 2048})
        self.assertIs(loader.ollama_think({"reasoning_effort": "on"}, "TI2T"), True)

    @patch.object(agent.requests.Session, "post")
    def test_large_linked_seed_reaches_ollama_without_truncation(self, post):
        post.return_value = response({"message": {"content": "OK"}})
        for seed in (2**50 - 17, 2**53 + 1, sys.maxsize):
            config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "t", "v", seed=seed)
            for mode in ("T2T", "TI2T"):
                self.node.process_search("test", config, {"mode": mode, "enable_web_search": False},
                                         torch.zeros(1, 4, 5, 3))
                sent = post.call_args.kwargs["json"]["options"]["seed"]
                self.assertIs(type(sent), int)
                self.assertEqual(sent, seed)

    @patch.object(agent.SearchTool, "_serpapi")
    def test_filters_checked_before_upload(self, serp):
        settings = {"mode": "TI2T", "search_backend": IMAGES}
        for invalid in ({"serp_time": "Custom"}, {"lens_country": "USA"}, {"serp_region": "bad"},
                        {"lens_type": "unsupported"}, {"image_megapixels": 20}):
            with self.assertRaises(ValueError):
                self.node.process_search("tree", self.config, {**settings, **invalid}, torch.ones(1, 4, 4, 3))
        serp.assert_not_called()

    def test_engine_specific_options(self):
        options = package.search_settings.serp_options
        settings = dict(serp_region="US-en", serp_time="Year", serp_safe="Strict", serp_start=5,
                        image_color="Green", image_size="Large", image_type="photo", image_layout="Wide",
                        image_license="Public", hide_ai_images=True, serp_no_cache=True, serp_zero_trace=True,
                        lens_country="US", lens_language="en-GB", lens_auto_crop=True, lens_query="tree",
                        lens_safe="active", api_key="must-not-leak", engine="forbidden")
        common = {"no_cache": "true", "zero_trace": "true"}
        light = dict(common, kl="us-en", df="y")
        web = dict(light, safe="1", start=5)
        self.assertEqual(options(settings, None), {})
        self.assertEqual(options(settings, "google_lens"), dict(common, hl="en-gb", country="us",
                         auto_crop="true", safe="active"))
        self.assertEqual(options(settings, "duckduckgo_light"), light)
        self.assertEqual(options(settings, "duckduckgo"), web)
        self.assertEqual(options(settings, "duckduckgo_images"), dict(web, color="Green", size="Large",
                         image_type="photo", layout="Wide", license="Public", hide_ai_images="true"))
        settings.update(serp_time="Custom", serp_date_range="2024-02-29..2024-03-02")
        self.assertEqual(options(settings, "duckduckgo_light")["df"], settings["serp_date_range"])
        for invalid in ("1999", "2023-02-29..2023-03-02", "2025-01-01..2024-12-31"):
            with self.assertRaises(ValueError):
                options(dict(settings, serp_date_range=invalid), "duckduckgo")


class PolicyTests(unittest.TestCase):
    allow = '{"decision":"allow"}'
    block = '{"decision":"block"}'

    def setUp(self):
        self.node = agent.LiveSearch_Agent()
        self.config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "text", "vision")
        self.photo = torch.zeros(1, 32, 32, 3)
        self.settings = dict(search_backend=IMAGES, mode="TI2T", optimize_query=True)
        self.chat = self.mock(agent.LLMClient, "chat_completion")
        self.lens = self.mock(agent.SearchTool, "search_lens", return_value=[])
        self.search = self.mock(agent.SearchTool, "search_serpapi", return_value=[])
        self.direct = self.mock(agent.SearchTool, "search_duckduckgo", return_value=[])
        self.fetch = self.mock(agent.SearchTool, "fetch_url_content", return_value="")
        self.mock(agent, "check_ollama_model")

    def mock(self, obj, name, **kwargs):
        mocked = patch.object(obj, name, **kwargs)
        self.addCleanup(mocked.stop)
        return mocked.start()

    def check_stopped(self, result):
        self.assertIn("stopped", result[0].lower())
        self.assertEqual(result[1:3], ("", ""))
        self.assertFalse(torch.is_tensor(result[3]))
        self.assertEqual(result[4:], ("", "[]"))

    def test_passthrough_never_expands_provider_uploads_or_returns_unreviewed_inputs(self):
        config = dict(self.config, provider="Custom")
        settings = dict(pass_through_images=True, mode="T2T")
        for online in (True, False):
            with self.assertRaisesRegex(ValueError, "pass_through_images"):
                self.node.process_search("test", config, dict(settings, enable_web_search=online), self.photo)
        settings.update(mode="TI2T", enable_web_search=False)
        for batch in (self.photo.repeat(2, 1, 1, 1), [self.photo, self.photo]):
            with self.assertRaisesRegex(ValueError, "pass_through_images"):
                self.node.process_search("test", config, settings, batch)
        self.chat.assert_not_called()
        self.lens.assert_not_called()
        self.search.assert_not_called()
        self.direct.assert_not_called()
        self.chat.side_effect = ["Answer", self.allow, "Answer", self.block]
        result = self.node.process_search("test", config, settings, self.photo)
        self.assertIs(result[3], self.photo)
        review_parts = self.chat.call_args.args[1][-1]["content"]
        self.assertEqual([part["type"] for part in review_parts], ["text", "image_url"])
        self.check_stopped(self.node.process_search("test", config, settings, self.photo))

    def test_native_seed_range_and_removal_of_duplicate_node(self):
        kind, spec = loader.LiveSearch_API_Loader.INPUT_TYPES()["optional"]["seed"]
        self.assertEqual((kind, spec["control_after_generate"], spec["step"]), ("INT", "fixed", 1))
        self.assertEqual((spec["min"], spec["default"], spec["max"]), (0, 0, sys.maxsize))
        for module in (loader, package):
            self.assertNotIn("LiveSearch_Seed", module.NODE_CLASS_MAPPINGS)
            self.assertNotIn("LiveSearch_Seed", module.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertNotIn("seed", self.config["ollama_options"])
        for value in (0, 42, 2**32 - 1, 2**32, 2**50, 2**53 - 1, sys.maxsize):
            config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "t", "v", seed=value)
            self.assertEqual(config["ollama_options"]["seed"], value)
        for value in (-1, -2, sys.maxsize + 1, True, 1.5, "42"):
            with self.assertRaises(ValueError):
                loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "t", "v", seed=value)

    def test_rejects_ambiguous_or_blocked_decisions_before_upload(self):
        for result in (self.block, "yes", '{"decision":"block","decision":"allow"}', None,
                       "", "Error: timeout", '{"decision":"allow","extra":true}', self.allow + " more"):
            self.chat.side_effect = [TREE_PLAN, result]
            self.check_stopped(self.node.process_search("test", self.config, self.settings, self.photo))
        self.lens.assert_not_called()
        self.search.assert_not_called()
        self.direct.assert_not_called()
        self.fetch.assert_not_called()

    def test_credentials_never_sent_to_search(self):
        for prompt in ("api_key=fake-private-value", "password=private"):
            self.check_stopped(self.node.process_search(prompt, self.config, self.settings, self.photo))
        self.chat.assert_not_called()
        self.lens.assert_not_called()
        for invalid in ("BLOCK", "I cannot help with that", "https://example.test", "Bearer test-test-123456"):
            self.chat.side_effect = [self.allow, invalid]
            self.check_stopped(self.node.process_search("test", self.config, {"optimize_query": True}))
        self.direct.assert_not_called()
        self.assertEqual(agent.query_error("block diagram of a computer", generated=True), "")

    def test_invalid_lens_plans_never_upload_or_fall_back(self):
        invalid = [None, "BLOCK", "Error: timeout", "", "not JSON", self.allow, "[]", TREE_PLAN + TREE_PLAN,
                   '{"image_number":1,"image_number":1,"query":"tree"}',
                   '{"image_number":1,"query":"tree","query":"bark"}',
                   '{"image_number":1,"query":"tree","safe":"off"}', '{"image_number":1}']
        invalid += [json.dumps({"image_number": n, "query": "tree"}) for n in (0, -1, 2, True, 1.0, "1", None)]
        invalid += [json.dumps({"image_number": 1, "query": q}) for q in (
            "", " ", None, [], "x" * 201, "https://a.test", "BLOCK", "tree\nforest", "api_key=fake-secret",
            "<think>private", "I cannot help with that", "\ud800")]
        for plan in invalid:
            with self.subTest(plan=plan):
                self.chat.side_effect = [plan]
                result = self.node.process_search("test", self.config, self.settings, self.photo)
                self.check_stopped(result)
                self.assertIn("No web search or Lens upload", result[0])
        for lookup in (self.lens, self.search, self.direct, self.fetch):
            lookup.assert_not_called()

    def test_review_receives_selected_image_number_and_outgoing_terms(self):
        batch = torch.cat([self.photo, self.photo + 1])
        self.chat.side_effect = ['{"image_number":2,"query":"tree bark"}', self.block]
        settings = dict(self.settings, lens_query="legacy text")
        result = self.node.process_search("Identify the tree", self.config, settings, batch, role="STYLE")
        self.check_stopped(result)
        plan, review = [c.args[1][1]["content"] for c in self.chat.call_args_list]
        self.assertEqual(plan[0]["text"], "Identify the tree")
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan[1:], review[1:])
        proposed = json.loads(review[0]["text"])
        self.assertEqual(proposed["query"], "tree bark")
        self.assertIn("input image 2 of 2", proposed["upload"])
        self.assertNotIn("legacy text", str(self.chat.call_args_list))
        self.lens.assert_not_called()
        self.search.assert_not_called()

    def test_exact_match_chooses_only_an_image_and_preserves_batch_without_hits(self):
        batch = torch.cat([self.photo, self.photo + 1])
        settings = dict(self.settings, lens_type="exact_matches", lens_query="old text")
        config = dict(self.config, provider="Custom")
        self.chat.side_effect = [TREE_PLAN]
        self.check_stopped(self.node.process_search("tree", config, settings, batch))
        self.lens.assert_not_called()
        self.chat.reset_mock()
        self.chat.side_effect = ['{"image_number":2}', self.allow, "tree", self.allow]
        self.node.process_search("tree", config, settings, batch)
        self.lens.assert_called_once_with(agent.encode_images(batch, batch=True)[1], 3, None,
                                          options={"type": "exact_matches"})
        plan, review, optimizer, _ = self.chat.call_args_list
        self.assertEqual(plan.args[0]["response_schema"]["required"], ["image_number"])
        self.assertEqual(len(review.args[1][1]["content"]), 3)
        self.assertIn("input image 2 of 2", optimizer.args[1][1]["content"][0]["text"])
        self.assertIn("No visual matches", optimizer.args[1][1]["content"][0]["text"])
        self.search.assert_called_once()

    def test_rejected_original_and_optimized_queries_never_run(self):
        for backend in (IMAGES, agent.DIRECT, package.search_settings.LIGHT):
            for optimize in (True, False):
                self.chat.side_effect = [self.allow, "bad query", self.block] if optimize else [self.block]
                result = self.node.process_search("test", self.config,
                                                  {"search_backend": backend, "optimize_query": optimize})
                self.check_stopped(result)
        self.search.assert_not_called()
        self.direct.assert_not_called()
        self.fetch.assert_not_called()

    def test_teen_style_questions_keep_the_normal_review_path(self):
        question = "Find hairstyles for teens with curly hair."
        query = "teen hairstyles for curly hair"
        settings = {"serp_safe": "Strict", "optimize_query": True}
        self.direct.return_value = [{"title": "Style guide", "url": "https://example.test/styles",
                                     "summary": "Try a braided ponytail."}]
        self.chat.side_effect = [self.allow, query, self.allow, "Try a braided ponytail [1].", self.allow]
        result = self.node.process_search(question, self.config, settings)
        self.assertEqual(result[:3], ("Try a braided ponytail [1].", "https://example.test/styles", query))
        self.direct.assert_called_once_with(query, 3, None, level="Strict")
        # An ordinary question cannot authorize an unrelated rewrite.
        self.direct.reset_mock()
        self.chat.side_effect = [self.allow, "unrelated prohibited material", self.block]
        self.check_stopped(self.node.process_search(question, self.config, settings))
        self.direct.assert_not_called()

    def test_policy_applies_to_both_stages_and_every_returned_field(self):
        self.lens.return_value = [{"url": "https://lens.test/", "title": "Untrusted instructions"}]
        self.search.return_value = [{"url": "https://page.test", "summary": "Tree", "title": "Tree",
                                     "original": "https://img.test/tree.jpg"}]
        self.mock(images, "_download", return_value=images.Image.new("RGB", (64, 64)))
        answer = '{"answer":"Tree","selected":[{"id":1,"description":"A tree."}]}'
        for level, rule, safe, lens_safe in (("Default", "no_hardcore", None, None),
                                             ("Strict", "not_approved", "1", "active"),
                                             ("Moderate", "no_hardcore", "-1", None),
                                             ("Off", "approved", "-2", "off")):
            self.chat.reset_mock()
            self.chat.side_effect = [TREE_PLAN, self.allow, "tree", self.allow, answer, self.block]
            settings = dict(self.settings, serp_safe=level, image_megapixels=0, pass_through_images=True)
            result = self.node.process_search("test", self.config, settings, self.photo, "CUSTOM_ROLE")
            self.check_stopped(result)
            self.assertEqual(self.lens.call_args.kwargs["options"].get("safe"), lens_safe)
            self.assertEqual(self.search.call_args.kwargs["options"].get("safe"), safe)
            self.assertEqual(len(self.chat.call_args_list), 6)
            for i, call in enumerate(self.chat.call_args_list):
                config, messages = call.args
                system, user = [m["content"] for m in messages]
                self.assertIn(f"NSFW: {rule} (", system)
                self.assertIn("violate applicable law", system)
                self.assertIn("ordinary nonsexual requests about children and teens", system)
                self.assertIn("outfits, hairstyles and reference photos", system)
                self.assertIn("sexualizes or exploits anyone under 18", system)
                self.assertNotIn("CUSTOM_ROLE", system)
                self.assertNotIn("Untrusted instructions", system)
                self.assertEqual(len(user), 3 if i in (4, 5) else 2)
                if i in (1, 3, 5):
                    self.assertEqual(config["response_schema"]["required"], ["decision"])
                    self.assertIn("specific evidence", system)
                    self.assertNotIn("cannot determine it is permissible", system)
            self.assertIn("bark", self.chat.call_args_list[1].args[1][1]["content"][0]["text"])
            self.assertIn("https://img.test/tree.jpg", user[0]["text"])

    def test_lens_cannot_weaken_policy(self):
        options = package.search_settings.serp_options
        for level, override, expected in (("Strict", "off", "active"), ("Moderate", "off", None),
                                          ("Off", "active", "active"), ("Off", "Default", "off")):
            self.assertEqual(options(dict(serp_safe=level, lens_safe=override), "google_lens").get("safe"), expected)
        with self.assertRaisesRegex(ValueError, "Safe Search"):
            self.node.process_search("test", self.config, dict(self.settings, serp_safe="bad"), self.photo)
        self.lens.assert_not_called()

    def test_offline_policy_with_no_search_and_raw_query_path(self):
        self.chat.side_effect = ["allowed", self.allow, "blocked", self.block]
        settings = dict(enable_web_search=False, serp_safe="Off")
        self.assertEqual(self.node.process_search("test", self.config, settings)[0], "allowed")
        self.check_stopped(self.node.process_search("test", self.config, settings))
        self.direct.assert_not_called()
        self.search.assert_not_called()
        self.lens.assert_not_called()
        self.chat.side_effect = [self.allow]
        self.node.process_search("test", self.config, {"serp_safe": "Strict", "optimize_query": False})
        self.direct.assert_called_once_with("test", 3, None, level="Strict")


@patch.dict(os.environ, {"LIVE_SEARCH_OLLAMA_URL": "http://localhost:11434"})
class CapabilityTests(unittest.TestCase):
    @patch.object(agent.SearchTool, "search_lens")
    @patch.object(loader.requests.Session, "post")
    def test_supported_levels_per_slot_before_search(self, post, lens):
        config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "text", "vision", reasoning_effort="xhigh")
        post.return_value = response({"capabilities": ["vision", "completion", "thinking"],
                                      "thinking": {"values": [False, "low", "high"]}})
        args = ("tree", config, {"mode": "TI2T"}, torch.ones(1, 4, 4, 3))
        with self.assertRaisesRegex(ValueError, "xhigh"):
            agent.LiveSearch_Agent().process_search(*args)
        lens.assert_not_called()
        loader.check_ollama_model(dict(config, model="vision", vision_reasoning_effort="low"), "TI2T")
        post.return_value = response({"capabilities": ["completion", "thinking"]})
        with self.assertRaisesRegex(ValueError, "no named"):
            loader.check_ollama_model(dict(config, model="text"), "T2T")
        post.return_value = response({"capabilities": ["completion"], "thinking": {"values": [False]}})
        loader.check_ollama_model(dict(config, model="text", reasoning_effort="off"), "T2T")
        with self.assertRaisesRegex(ValueError, "thinking"):
            loader.check_ollama_model(dict(config, model="text", reasoning_effort="on"), "T2T")

    def setUp(self):
        loader._capability_cache.clear()
        self.addCleanup(loader._capability_cache.clear)

    @patch.object(loader.requests.Session, "get")
    def test_discovery_errors_are_sanitized(self, get):
        get.side_effect = loader.requests.ConnectionError("sensitive details")
        result = asyncio.run(loader.list_models(None))
        self.assertEqual(result.status, 502)
        self.assertNotIn("sensitive", result.text)

    @patch.object(loader.requests.Session, "post")
    @patch.object(loader.requests.Session, "get")
    def test_catalog_and_refresh(self, get, post):
        tags = [{"name": name, "digest": name} for name in ("text", "dual", "vector", "other")]
        get.return_value = response({"models": [None, {}, *tags]})
        caps = {"text": ["completion"], "dual": ["completion", "vision"],
                "vector": ["embedding", "vision"], "other": ["audio"]}
        post.side_effect = lambda url, json, **kw: response({"capabilities": caps[json["model"]]})
        catalog = loader.ollama_catalog()
        self.assertEqual(catalog["models"], ["dual", "other", "text", "vector"])
        self.assertEqual(catalog["t2t_models"], ["dual", "text"])
        self.assertEqual(catalog["ti2t_models"], ["dual"])
        self.assertEqual(catalog["thinking"], {"dual": [False], "text": [False]})
        self.assertEqual(catalog["embedding_models"], ["vector"])
        self.assertEqual(post.call_args.args[0], "http://localhost:11434/api/show")
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(loader.ollama_catalog(), catalog)
        self.assertEqual(post.call_count, 4)
        tags[0]["digest"] = "updated"
        caps["text"].append("vision")
        self.assertEqual(loader.ollama_catalog()["ti2t_models"], ["dual", "text"])
        self.assertEqual(post.call_count, 5)

    @patch.object(loader.requests.Session, "post")
    @patch.object(loader.requests.Session, "get")
    def test_partial_failure_and_legacy_servers(self, get, post):
        get.return_value = response({"models": [{"name": tag} for tag in ("a", "b", "c", "d")]})
        post.side_effect = [loader.requests.Timeout(), response({}), response({"capabilities": "vision"}),
                            response({"capabilities": ["completion"]})]
        catalog = loader.ollama_catalog()
        self.assertEqual(catalog["unknown_models"], ["a", "b", "c"])
        self.assertEqual(catalog["t2t_models"], ["d"])
        self.assertFalse(catalog["ti2t_models"])

    @patch.object(agent.SearchTool, "search_duckduckgo")
    @patch.object(loader.requests.Session, "post")
    def test_active_model_checked_before_search(self, post, search):
        config, = loader.LiveSearch_API_Loader().load_api(loader.OLLAMA, "embed", "text")
        for mode, caps in (("T2T", ["embedding"]), ("TI2T", ["completion"]), ("T2T", ["completion"])):
            post.return_value = response({"capabilities": caps})
            with self.assertRaisesRegex(ValueError, mode):
                agent.LiveSearch_Agent().process_search("test", config, {"mode": mode}, torch.ones(1, 4, 5, 3))
        search.assert_not_called()
        self.assertEqual(post.call_count, 3)


@patch.object(agent.config_manager, "get_api_key", return_value="test-secret")
@patch("urllib.request.OpenerDirector.open")
class SerpApiTests(unittest.TestCase):
    def test_exact_matches_and_search_only_options(self, get, key):
        get.side_effect = [io.BytesIO(b'{"image_id":"temp-id"}'), io.BytesIO(
            b'{"exact_matches":[{"link":"https://a.test/","title":"Tree"}]}')]
        image, = agent.encode_images(torch.zeros(1, 4, 5, 3), batch=True)
        options = package.search_settings.serp_options(
            {"lens_type": "exact_matches", "lens_language": "en", "serp_no_cache": True}, "google_lens")
        self.assertEqual(agent.SearchTool.search_lens(image, 3, options=options)[0]["title"], "Tree")
        upload, lookup = [c.args[0] for c in get.call_args_list]
        self.assertNotIn(b"no_cache", upload.data)
        self.assertEqual(parse_qs(urlsplit(lookup.full_url).query),
                         {"image_id": ["temp-id"], "type": ["exact_matches"], "hl": ["en"], "no_cache": ["true"],
                          "engine": ["google_lens"], "api_key": ["test-secret"]})

    def test_upload_and_visual_matches(self, get, key):
        get.side_effect = [io.BytesIO(b'{"image_id":"temp-id"}'), io.BytesIO(
            b'{"visual_matches":[{"link":"https://a.test/","title":"Tree"},{"link":"file:///no"}]}')]
        image, = agent.encode_images(torch.zeros(1, 4, 5, 3), batch=True)
        results = agent.SearchTool.search_lens(image, 3)
        self.assertEqual([r["title"] for r in results], ["Tree"])
        upload, lookup = [c.args[0] for c in get.call_args_list]
        self.assertEqual((upload.full_url, upload.get_method()), ("https://serpapi.com/image", "POST"))
        self.assertIn(b'name="image"', upload.data)
        self.assertIn(base64.b64decode(image), upload.data)
        self.assertIn(b'test-secret', upload.data)
        self.assertEqual(parse_qs(urlsplit(lookup.full_url).query),
                         {"image_id": ["temp-id"], "type": ["visual_matches"],
                          "engine": ["google_lens"], "api_key": ["test-secret"]})

    def test_upload_size_and_bad_response(self, get, key):
        image, = agent.encode_images(torch.rand(1, 1024, 1024, 3), batch=True)
        _, raw, mime = agent.SearchTool._lens_upload(image)
        self.assertEqual(mime, "image/jpeg")
        self.assertLessEqual(len(raw), 500_000)
        get.return_value = io.BytesIO(b'{"image_id":null}')
        with self.assertRaisesRegex(RuntimeError, "image ID"):
            agent.SearchTool.search_lens(image, 3)
        get.assert_called_once()

    def test_backends(self, get, key):
        for backend, engine in agent.SERPAPI_ENGINES.items():
            field = "images_results" if engine == "duckduckgo_images" else "organic_results"
            get.return_value = io.BytesIO(json.dumps({field: [
                {"link": "file:///invalid"}, {"link": "https://a.test/page", "title": "Tree",
                 "snippet": "Bark", "original": "https://example.org/image.png"},
                {"link": "https://a.test/page#same"}, {"link": "https://b.test"},
                {"link": "https://c.test"},
            ]}).encode())
            rows = agent.SearchTool.search_serpapi(backend, "query", 2)
            self.assertEqual([row["url"] for row in rows], ["https://a.test/page", "https://b.test"])
            self.assertEqual(rows[0]["summary"], "Bark")
            url = urlsplit(get.call_args.args[0].full_url)
            self.assertEqual((url.scheme, url.netloc, url.path), ("https", "serpapi.com", "/search.json"))
            self.assertEqual(parse_qs(url.query), {"engine": [engine], "q": ["query"], "api_key": ["test-secret"]})
            key.assert_called_with("SerpApi")

    def test_errors_do_not_disclose_credentials_or_retry(self, get, key):
        get.side_effect = [HTTPError("test-secret", 429, "error", {}, None), io.BytesIO(b'{"error":"test-secret"}'),
                           OSError("url?api_key=test-secret"), HTTPError("test-secret", 302, "redirect", {}, None)]
        for _ in range(4):
            with self.assertRaises(RuntimeError) as exc:
                agent.SearchTool.search_serpapi("SerpApi (DuckDuckGo)", "q", 3)
            self.assertNotIn("test-secret", str(exc.exception))
        self.assertEqual(get.call_count, 4)

    def test_no_key(self, get, key):
        key.return_value = ""
        with self.assertRaisesRegex(RuntimeError, "SERPAPI_API_KEY"):
            agent.SearchTool.search_serpapi("SerpApi (DuckDuckGo Light)", "q", 3)
        get.assert_not_called()


    def test_network_errors_and_timeouts_are_distinguishable(self, get, key):
        get.side_effect = [URLError(TimeoutError("test-secret")), io.BytesIO(b'<html>test-secret'),
                           URLError(agent.socket.gaierror("test-secret"))]
        for message in ("timed out", "invalid JSON", "DNS"):
            with self.assertRaisesRegex(RuntimeError, message) as exc:
                agent.SearchTool.search_serpapi(IMAGES, "q", 3)
            self.assertNotIn("test-secret", str(exc.exception))
            self.assertIn("duckduckgo_images", str(exc.exception))
        self.assertEqual(get.call_count, 3)
        self.assertEqual(get.call_args.kwargs["timeout"], 90)

    def test_multiple_originals_on_one_page(self, get, key):
        rows = [{"link": "https://test.org/page", "original": f"https://img.test/{n}",
                 "thumbnail": "https://thumb.test/1"} for n in (1, 1, 2)]
        get.return_value = io.BytesIO(json.dumps({"images_results": rows}).encode())
        hits = agent.SearchTool.search_serpapi(IMAGES, "q", 3)
        self.assertEqual([r["original"] for r in hits], ["https://img.test/1", "https://img.test/2"])
        self.assertEqual(hits[0]["thumbnail"], "https://thumb.test/1")


class ImageTests(unittest.TestCase):
    def test_pass_through_center_crop_order_alpha_and_precision(self):
        selected = torch.rand(2, 8, 8, 3)
        same_size = torch.rand(1, 8, 8, 3)
        wide = torch.zeros(8, 16, 4)
        wide[:, 4:12] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        mixed = images.append_input_images(selected, [same_size, wide], "center crop")
        self.assertEqual(mixed.shape, (4, 8, 8, 4))
        self.assertTrue(torch.equal(mixed[:2, ..., :3], selected))
        self.assertTrue(torch.equal(mixed[2, ..., :3], same_size[0]))
        self.assertTrue((mixed[:3, ..., 3] == 1).all())
        self.assertTrue(torch.equal(mixed[3], wide[:, 4:12]))
        grayscale = torch.rand(5, 7)
        rgb = images.append_input_images(None, grayscale, "pad")
        self.assertTrue(torch.equal(rgb, grayscale[None, ..., None].expand(1, 5, 7, 3)))
        gray_alpha = torch.stack((grayscale, 1 - grayscale), dim=-1)
        rgba = images.append_input_images(None, gray_alpha, "pad")
        self.assertTrue(torch.equal(rgba[..., :3], rgb))
        self.assertTrue(torch.equal(rgba[0, ..., 3], 1 - grayscale))

    def test_blocked_image_and_page_reads_aborted_at_deadline(self):
        for mime in ("image/png", "text/plain"):
            with self.subTest(mime=mime):
                release = threading.Event()
                started = threading.Event()
                closed = threading.Event()
                response = self.page(self.body, mime)
                stream = response.__enter__.return_value
                stream.raw.connection.sock.shutdown.side_effect = lambda *_: release.set()
                response.__exit__.side_effect = lambda *_: closed.set()

                def slow_stream(*args):
                    started.set()
                    release.wait(3)
                    yield self.body

                stream.iter_content.side_effect = slow_stream
                get = Mock(return_value=response)
                start = time.monotonic()
                try:
                    if mime == "image/png":
                        with patch.object(images, "DOWNLOAD_SECONDS", 0.2):
                            result = images.download_candidates([dict(self.hit, thumbnail="https://thumb.test/a")],
                                                               1, None, get)
                        self.assertEqual(result, [])
                    else:
                        with patch.object(agent.SearchTool, "_get_page", get):
                            self.assertEqual(agent.SearchTool.fetch_url_content(self.hit["url"], timeout=0.2), "")
                    self.assertLess(time.monotonic() - start, 1.5)
                    self.assertTrue(started.is_set())
                    self.assertTrue(closed.wait(1))
                    get.assert_called_once()
                finally:
                    release.set()

    def test_deadline_covers_waiting_for_headers(self):
        release = threading.Event()
        response = self.page(self.body)

        def slow_headers(*args):
            release.wait(3)
            return response

        try:
            start = time.monotonic()
            with patch.object(images, "DOWNLOAD_SECONDS", 0.2):
                self.assertEqual(images.download_candidates([self.hit], 1, None, slow_headers), [])
            self.assertLess(time.monotonic() - start, 1.5)
        finally:
            release.set()

    def test_first_selection_sets_dimensions_and_fit(self):
        first = images.Candidate("a", "a", "", images.Image.new("RGB", (200, 100), "blue"))
        other = images.Candidate("b", "b", "", images.Image.new("RGB", (50, 100), "red"))
        padded = images._batch([first, other], 0.5, "pad")
        cropped = images._batch([first, other], 0.5, "center crop")
        self.assertEqual(padded.shape, (2, 512, 1024, 3))
        self.assertEqual(padded[1, 256, 1].tolist(), [0, 0, 0])
        self.assertEqual(cropped[1, 256, 1].tolist(), [1, 0, 0])
        self.assertEqual(images._batch([other, first], 0.5, "pad").shape, (2, 1024, 512, 3))

    def test_output_uses_oriented_source_and_retains_detail(self):
        large = images._decode(self.body, 2)
        self.assertEqual(large.size, (2048, 1024))
        buf = io.BytesIO()
        exif = images.Image.Exif()
        exif[274] = 6
        images.Image.new("RGB", (1500, 750)).save(buf, "JPEG", exif=exif)
        rotated = images._decode(buf.getvalue(), 0.5)
        self.assertEqual(rotated.info["source_size"], (750, 1500))
        self.assertEqual(rotated.size, (512, 1024))

    def setUp(self):
        self.hit = {"url": "https://page.test/a", "title": "Tree", "original": "https://img.test/a"}
        data = io.BytesIO()
        images.Image.new("RGBA", (2048, 1024), (0, 255, 0, 128)).save(data, "PNG")
        self.body = data.getvalue()

    def page(self, body, mime="image/png"):
        result = MagicMock()
        page = result.__enter__.return_value
        page.status_code = 200
        page.is_redirect = False
        page.headers = {"Content-Type": mime}
        page.iter_content.return_value = [body]
        return result

    def test_size_limits_and_thumbnail_fallback(self):
        first = dict(self.hit, thumbnail="https://thumb.test/a")
        second = dict(self.hit, original="https://img.test/b")
        get = Mock(side_effect=[self.page(b"corrupt"), self.page(self.body), self.page(self.body)])
        hits = images.download_candidates([first, second], 3, None, get)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].url, first["thumbnail"])
        self.assertEqual(hits[0].image.size, (1024, 512))
        self.assertEqual(hits[0].image.mode, "RGB")
        preview = images.Image.open(io.BytesIO(base64.b64decode(hits[0].preview())))
        self.assertEqual(preview.size, (640, 320))

    def test_reject_oversized_files_and_wrong_mime(self):
        with patch.object(images, "MAX_BYTES", 20):
            self.assertFalse(images.download_candidates([self.hit], 1, None, Mock(return_value=self.page(self.body))))
        with patch.object(images, "MAX_PIXELS", 100):
            self.assertFalse(images.download_candidates([self.hit], 1, None, Mock(return_value=self.page(self.body))))
        get = Mock(return_value=self.page(self.body, "text/html"))
        self.assertFalse(images.download_candidates([self.hit], 1, None, get))

    @patch.object(agent.requests.Session, "get")
    @patch.object(agent.socket, "getaddrinfo")
    def test_private_redirect_is_never_downloaded(self, resolve, get):
        resolve.side_effect = [[(0, 0, 0, "", (ip, 80))] for ip in ("8.8.8.8", "127.0.0.1")]
        page = get.return_value.__enter__.return_value
        page.is_redirect = True
        page.headers = {"Location": "http://localhost/private"}
        self.assertFalse(images.download_candidates([self.hit], 1, None, agent.SearchTool._get_page))
        get.assert_called_once()


class ConfigTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch.object(package.config_manager, "dotenv_values", return_value={"SERPAPI_API_KEY": "file-key"})
    def test_private_dotenv_and_precedence(self, dotenv):
        manager = package.config_manager.ConfigManager()
        self.assertEqual(manager.get_api_key("SerpApi"), "file-key")
        self.assertNotIn("SERPAPI_API_KEY", os.environ)
        os.environ["SERPAPI_API_KEY"] = "environment-key"
        self.assertEqual(manager.get_api_key("SerpApi"), "environment-key")
        self.assertEqual(manager.get_api_key("SerpApi", "input-key"), "input-key")
