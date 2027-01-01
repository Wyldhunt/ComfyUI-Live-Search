import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const ollama = "Ollama (Local)";
const refreshNode = Symbol("refreshLiveSearch");
const seedModes = new Set(["fixed", "increment", "decrement", "randomize"]);
let hasSeedControl = false;
let samplers = [];
const normalize = url => url.trim().replace(/\/+$/, "").replace(/\/(?:v1(?:\/chat\/completions)?|api(?:\/chat|\/tags|\/show)?)$/, "");

function replaceLegacySampler(values, key, spec) {
    const value = values?.[key];
    // The old widgets reserved [min - 1, min) for "leave unset". Negative penalties can be valid.
    if (typeof value === "number" && value >= spec.min - 1 && value < spec.min) {
        values[key] = spec.default;
    }
}

function setup(node, catalog) {
    const widget = name => node.widgets.find(w => w.name === name);
    const provider = widget("provider");
    const base = widget("base_url");
    const models = [widget("t2t_model"), widget("ti2t_model")];
    const efforts = [widget("reasoning_effort"), widget("vision_reasoning_effort")];
    const defaults = efforts.map(w => [...(w?.options?.values ?? [])]);
    let thinking = {};
    function refreshEfforts() {
        efforts.forEach((w, i) => {
            if (!w) return; // A server running the previous loader can still serve this script.
            const levels = thinking[models[i].value];
            const named = (Array.isArray(levels) ? levels : []).filter(v => typeof v === "string");
            const common = i ? ["inherit", "default", "off", "on"] : ["default", "off", "on"];
            let values = defaults[i];
            if (Array.isArray(levels)) {
                // Older /api/show responses can declare thinking without a named-level list.
                if (!levels.length) values = [...common, "low", "medium", "high", "max"];
                else if (levels.every(level => level === false)) values = common.filter(v => v !== "on");
                else values = [...common, ...named];
            }
            // Never overwrite a saved effort on restore. Execution validates the active slot.
            w.options.values = [...new Set([...values, w.value].filter(Boolean))];
        });
    }
    const empty = ["No T2T models available", "No VLM models available"];
    let generation = 0;
    const button = node.addWidget("button", "Refresh models", null, () => refresh(true),
        { serialize: false });
    function display(lists, preserve, label, incompatible = []) {
        models.forEach((model, i) => {
            const values = [...lists[i]];
            const saved = preserve && model.value && model.value !== empty[i];
            if (saved && !incompatible[i] && !values.includes(model.value)) {
                values.push(model.value);
            }
            if (!values.length) values.push(empty[i]);
            model.options.values = values;
            if (!saved && !values.includes(model.value)) model.value = values[0];
        });
        refreshEfforts();
        button.name = label;
        node.setDirtyCanvas(true, true);
    }
    async function refresh(preserve) {
        const current = ++generation;
        for (const {name, spec} of samplers) replaceLegacySampler(widget(name), "value", spec);
        const config = catalog[provider.value];
        if (!config) return;
        thinking = {};
        if (provider.value !== ollama) {
            display([config.t2t_models, config.ti2t_models], preserve, "Refresh models");
            return;
        }
        if (!preserve) display([[], []], false, "Loading models…");
        button.name = "Loading models…";
        try {
            const response = await api.fetchApi("/live_search/ollama/models", { cache: "no-store" });
            const data = await response.json();
            if (current !== generation) return;
            if (!response.ok) throw new Error(data.error);
            if (base.value?.trim() && normalize(base.value) !== normalize(data.base_url)) {
                display([[], []], true, "Different host · enter tag via right-click");
                return;
            }
            // A running ComfyUI server may still have the older tags-only route.
            const lists = [data.t2t_models ?? data.models, data.ti2t_models ?? data.models];
            const unknown = data.unknown_models ?? [];
            const incompatible = models.map((m, i) => preserve && data.models.includes(m.value)
                && !unknown.includes(m.value) && !lists[i].includes(m.value));
            const missing = preserve && models.some((m, i) =>
                m.value && m.value !== empty[i] && !data.models.includes(m.value));
            let label = "Refresh Ollama models";
            if (!data.models.length) label = "No models · retry";
            else if (incompatible.some(Boolean)) label = "Incompatible saved model · refresh";
            else if (missing) label = "Saved tag missing · refresh";
            else if (unknown.length) label = unknown.length + " unverified · retry";
            else if (!lists[0].length && !lists[1].length) label = "No chat models · refresh";
            thinking = data.thinking ?? {};
            display(lists, preserve, label, incompatible);
        } catch (error) {
            if (current !== generation) return;
            console.warn("[LiveSearch]", error);
            display([[], []], true, "Ollama unavailable · retry");
        }
    }
    for (const w of [provider, base]) {
        const previous = w.callback;
        w.callback = function(...args) {
            previous?.apply(this, args);
            refresh(w === base);
        };
    }
    for (const model of models) {
        const previous = model.callback;
        model.callback = function(...args) {
            previous?.apply(this, args);
            refreshEfforts();
        };
    }
    node[refreshNode] = refresh;
    queueMicrotask(() => { if (!generation) refresh(false); });
}

app.registerExtension({
    name: "ComfyUI.LiveSearch.ModelSelector",
    beforeConfigureGraph(graph) {
        // Migrate both ComfyUI workflow formats before combo values are restored.
        const oldBackend = "SerpApi (Google Lens + DuckDuckGo Light)";
        const light = "SerpApi (DuckDuckGo Light)";
        const graphs = [graph, ...(graph?.definitions?.subgraphs ?? [])];
        for (const node of graphs.flatMap(g => g?.nodes ?? [])) {
            const values = node.widgets_values;
            // The native control is saved in the workflow, but is not a Python input.
            // Insert it before reasoning_effort in old positional workflows only.
            if (node.type === "LiveSearch_API_Loader" && hasSeedControl) {
                const named = node.widgets_values_named ?? (Array.isArray(values) ? undefined : values);
                const previous = named?.seed ?? values?.[8];
                if (typeof previous === "number") {
                    const mode = previous < 0 ? "randomize" : "fixed";
                    if (Array.isArray(values) && typeof values[8] === "number") {
                        if (!seedModes.has(values[9])) values.splice(9, 0, named?.control_after_generate ?? mode);
                        if (values[8] < 0) {
                            values[8] = 0;
                            values[9] = mode;
                        }
                    }
                    if (named?.seed < 0) {
                        named.seed = 0;
                        named.control_after_generate = mode;
                    } else if (named && named.control_after_generate == null) {
                        named.control_after_generate = values?.[9] ?? mode;
                    }
                }
                for (const {name, index, spec} of samplers) {
                    if (Array.isArray(values)) replaceLegacySampler(values, index, spec);
                    else replaceLegacySampler(values, name, spec);
                    replaceLegacySampler(node.widgets_values_named, name, spec);
                }
            }
            if (node.type !== "LiveSearch_Settings") continue;
            if (Array.isArray(values) && values[6] === oldBackend) values[6] = light;
            for (const named of [node.widgets_values_named, values]) {
                if (named?.search_backend === oldBackend) named.search_backend = light;
            }
        }
    },
    beforeRegisterNodeDef(type, data) {
        if (data.name !== "LiveSearch_API_Loader") return;
        hasSeedControl = Boolean(data.input.optional?.seed?.[1]?.control_after_generate);
        // The extra seed-control widget precedes all sampler values in positional saves.
        const fields = {...data.input.required, ...data.input.optional};
        samplers = Object.entries(fields).map(([name, [, spec]], index) => ({
            name, index: index + Number(hasSeedControl), spec,
        })).filter(({spec}) => spec?.live_search_sampler);
        const catalog = data.input.required.provider[1].live_search_models;
        const proto = type.prototype;
        const { onNodeCreated, onConfigure, getExtraMenuOptions } = proto;
        proto.onNodeCreated = function(...args) {
            const result = onNodeCreated?.apply(this, args);
            setup(this, catalog);
            return result;
        };
        proto.onConfigure = function(...args) {
            const result = onConfigure?.apply(this, args);
            this[refreshNode]?.(true);
            return result;
        };
        proto.getExtraMenuOptions = function(canvas, options) {
            const result = getExtraMenuOptions?.call(this, canvas, options);
            for (const name of ["t2t_model", "ti2t_model"]) {
                const w = this.widgets.find(item => item.name === name);
                options.push({ content: "Enter " + name, callback: () => {
                    const tag = window.prompt("Exact model name or tag", w.value)?.trim();
                    if (tag) {
                        w.value = tag;
                        this[refreshNode](true);
                    }
                }});
            }
            return result;
        };
    },
});
