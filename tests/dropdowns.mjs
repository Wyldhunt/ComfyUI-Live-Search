import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

let extension;
const pending = [];
const api = { fetchApi: () => new Promise(resolve => pending.push(data =>
    resolve({ok: !data.error, json: async () => ({
        base_url: "http://127.0.0.1:11434", ...(Array.isArray(data) ? {models: data} : data),
    })}))) };
const app = { registerExtension(value) { extension = value; } };
const source = readFileSync(new URL("../web/live_search.js", import.meta.url), "utf8");
const warnings = [];
vm.runInNewContext(source.replace(/^import .*$/gm, ""), {
    api, app, console: {warn: (...args) => warnings.push(args)}, queueMicrotask,
    window: {prompt: () => "  my-manual:vision  "},
});
const ollama = "Ollama (Local)";
const legacy = "SerpApi (Google Lens + DuckDuckGo Light)";
const light = "SerpApi (DuckDuckGo Light)";
const graph = {nodes: [
    {type: "LiveSearch_Settings", widgets_values: ["TI2T", true, 3, "English", true, "", legacy],
        widgets_values_named: {search_backend: legacy}},
    {type: "LiveSearch_Settings", widgets_values: {search_backend: legacy}},
    {type: "LiveSearch_Settings", widgets_values_named: {search_backend: "DuckDuckGo"}},
    {type: "Unrelated", widgets_values_named: {search_backend: legacy}},
]};
extension.beforeConfigureGraph(graph);
assert.equal(graph.nodes[0].widgets_values[6], light);
assert.equal(graph.nodes[0].widgets_values_named.search_backend, light);
assert.equal(graph.nodes[1].widgets_values.search_backend, light);
assert.equal(graph.nodes[2].widgets_values_named.search_backend, "DuckDuckGo");
assert.equal(graph.nodes[3].widgets_values_named.search_backend, legacy);
const catalog = {
    [ollama]: {},
    other: {t2t_models: ["text"], ti2t_models: ["vision"]},
};
const samplerDefaults = {top_k: 40, top_p: 0.9, min_p: 0, repeat_penalty: 1, repeat_last_n: 64,
    presence_penalty: 0, frequency_penalty: 0};
const samplerSpecs = Object.fromEntries(Object.entries(samplerDefaults).map(([name, value]) => [
    name, ["FLOAT", {default: value, min: ["presence_penalty", "frequency_penalty"].includes(name) ? -2 : 0,
        live_search_sampler: true}],
]));
class Loader {
    widgets = ["provider", "t2t_model", "ti2t_model", "base_url", "reasoning_effort", "vision_reasoning_effort",
        ...Object.keys(samplerDefaults)]
        .map(name => ({name, options: {}}));
    addWidget(type, name, value, callback) { return this.button = {name, callback}; }
    setDirtyCanvas() {}
}
extension.beforeRegisterNodeDef(Loader, {name: "LiveSearch_API_Loader",
    input: {required: {provider: [[], {live_search_models: catalog}], t2t_model: [], ti2t_model: []},
    optional: {api_key: [], base_url: [], temperature: [], max_tokens: [], timeout: [],
        seed: ["INT", {control_after_generate: "fixed"}], reasoning_effort: [], vision_reasoning_effort: [],
        num_ctx: [], keep_alive: [], ...samplerSpecs}}});
const oldLoader = {type: "LiveSearch_API_Loader", widgets_values:
    [ollama, "t", "v", "", "", 0.7, 60000, 240, -1, "default", "inherit", 50000, "0s", 20, 0.95]};
const modern = {type: oldLoader.type, widgets_values: [...oldLoader.widgets_values]};
modern.widgets_values[8] = 2 ** 50 - 17;
modern.widgets_values.splice(9, 0, "increment");
const previous = {type: oldLoader.type, widgets_values: [...oldLoader.widgets_values.slice(0, 8), null]};
const before = structuredClone([modern, previous]);
const subgraph = {nodes: [modern, previous], definitions: {subgraphs: [{nodes: [oldLoader]}]}};
extension.beforeConfigureGraph(subgraph);
extension.beforeConfigureGraph(subgraph);
assert.deepEqual(oldLoader.widgets_values.slice(8), [0, "randomize", "default", "inherit", 50000, "0s", 20, 0.95]);
const namedSeed = {type: oldLoader.type, widgets_values_named: {seed: 42}};
extension.beforeConfigureGraph({nodes: [namedSeed]});
assert.equal(namedSeed.widgets_values_named.control_after_generate, "fixed");
assert.deepEqual([modern, previous], before);
const oldValues = [-1, -1, -1, -1, -1, -3, -1.5];
const oldNamed = Object.fromEntries(Object.keys(samplerDefaults).map((name, i) => [name, oldValues[i]]));
const oldSampling = {type: oldLoader.type, widgets_values: [...oldLoader.widgets_values.slice(0, 14), ...oldValues],
    widgets_values_named: {...oldNamed, top_k: 20, presence_penalty: -1}};
const namedOnly = {type: oldLoader.type, widgets_values: {...oldNamed}};
const legacyGraph = {nodes: [oldSampling], definitions: {subgraphs: [{nodes: [namedOnly]}]}};
extension.beforeConfigureGraph(legacyGraph);
extension.beforeConfigureGraph(legacyGraph);
assert.deepEqual(oldSampling.widgets_values.slice(14), [40, 0.9, 0, 1, 64, 0, -1.5]);
assert.deepEqual(oldSampling.widgets_values_named, {...samplerDefaults, control_after_generate: "randomize", top_k: 20,
    presence_penalty: -1, frequency_penalty: -1.5});
assert.deepEqual(namedOnly.widgets_values, {...samplerDefaults, frequency_penalty: -1.5});
const node = new Loader();
node.onNodeCreated();
const [provider, text, vision, base, effort, visionEffort] = node.widgets;
provider.value = ollama;
text.value = "saved:q4";
vision.value = "saved:vision";
base.value = "http://127.0.0.1:11434/v1";
node.onConfigure();
pending.shift()(["first", "saved:q4", "saved:vision"]);
await new Promise(setImmediate);
assert.equal(text.value, "saved:q4");
assert.equal(vision.value, "saved:vision");
assert.equal(vision.options.values.length, 3);
node.onConfigure();
node.widgets.slice(6).forEach((w, i) => { w.value = oldValues[i]; });
provider.value = "other";
provider.callback();
assert.deepEqual(node.widgets.slice(6).map(w => w.value), [40, 0.9, 0, 1, 64, 0, -1.5]);
pending.shift()(["stale"]);
await new Promise(setImmediate);
assert.equal(text.value, "text");
assert.equal(vision.value, "vision");
provider.value = ollama;
provider.callback();
pending.shift()(["installed:latest"]);
await new Promise(setImmediate);
assert.equal(text.value, "installed:latest");
assert.equal(vision.value, "installed:latest");
const filtered = {
    models: ["text", "dual", "embed", "unknown"],
    t2t_models: ["text", "dual"], ti2t_models: ["dual"],
    embedding_models: ["embed"], unknown_models: ["unknown"],
    thinking: {text: [false, "low", "high", "xhigh", "future"], dual: [], plain: [false]},
};
async function finish(data = filtered) {
    pending.shift()(data);
    await new Promise(setImmediate);
}
provider.callback();
await finish();
assert.deepEqual([...text.options.values], ["text", "dual"]);
assert.deepEqual([...vision.options.values], ["dual"]);
assert.equal(vision.value, "dual");
assert.deepEqual([...effort.options.values], ["default", "off", "on", "low", "high", "xhigh", "future"]);
assert.deepEqual([...visionEffort.options.values], ["inherit", "default", "off", "on", "low", "medium", "high", "max"]);
text.value = "plain";
text.callback();
assert.deepEqual([...effort.options.values], ["default", "off"]);
effort.value = "future";
text.value = "dual";
text.callback();
assert.equal(effort.value, "future");
assert.ok(!effort.options.values.includes("xhigh") && effort.options.values.includes("future"));
assert.match(node.button.name, /unverified/);
vision.value = "text";
text.value = "embed";
node.onConfigure();
await finish();
assert.equal(vision.value, "text");
assert.equal(text.value, "embed");
assert.ok(!vision.options.values.includes("text") && !text.options.values.includes("embed"));
assert.match(node.button.name, /Incompatible/);
vision.value = "my-custom:tag";
text.value = "unknown";
node.button.callback();
await finish();
assert.equal(vision.value, "my-custom:tag");
assert.equal(text.value, "unknown");
assert.match(node.button.name, /missing/);
base.value = "http://other.example:11434";
base.callback();
await finish();
assert.deepEqual([...vision.options.values], ["my-custom:tag"]);
assert.match(node.button.name, /Different host/);
base.value = "";
provider.callback();
await finish({...filtered, models: ["embed"], t2t_models: [], ti2t_models: [], unknown_models: []});
assert.equal(vision.value, "No VLM models available");
assert.equal(text.value, "No T2T models available");
const menu = [];
node.getExtraMenuOptions(null, menu);
menu.find(item => item.content === "Enter ti2t_model").callback();
await finish({error: "server offline"});
assert.equal(warnings.length, 1);
assert.match(node.button.name, /unavailable/);
assert.equal(vision.value, "my-manual:vision");
node.button.callback();
await finish(filtered);
assert.equal(vision.value, "my-manual:vision");
assert.equal(text.value, "text");
console.log("Dropdown restore, sampling defaults, filtering, refresh and provider switching passed.");
