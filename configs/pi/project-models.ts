import { existsSync, readFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { streamGateway } from "./gateway-stream.ts";
import { withCustomModels } from "./custom-models.ts";

const contextWindow = 196608;
const maxTokens = 40960;

const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

export default function (pi: ExtensionAPI) {
  const gateway = {
    name: "Remote Models",
    baseUrl: process.env.WORLDWALKER_GATEWAY_URL || "https://gateway.example.invalid/v1",
    apiKey: process.env.WORLDWALKER_GATEWAY_API_KEY || "WORLDWALKER_GATEWAY_API_KEY",
    api: "openai-completions",
    streamSimple: streamGateway,
    models: [
      {
        id: "gpt-6-astra",
        name: "GPT-6 Astra",
        api: "openai-responses",
        reasoning: true,
        thinkingLevelMap: {
          off: null,
          minimal: null,
          low: "low",
          medium: "medium",
          high: "high",
          xhigh: "xhigh",
          max: "max",
        },
        input: ["text", "image"],
        cost,
        contextWindow,
        maxTokens,
        compat: {
          supportsDeveloperRole: false,
          supportsStrictMode: false,
        },
      },
      {
        id: "gpt-6.1-sol",
        name: "GPT-6.1 Sol",
        api: "openai-responses",
        reasoning: true,
        thinkingLevelMap: {
          off: null,
          minimal: null,
          low: "low",
          medium: "medium",
          high: "high",
          xhigh: "xhigh",
          max: "max",
        },
        input: ["text", "image"],
        cost,
        contextWindow,
        maxTokens,
        compat: {
          supportsDeveloperRole: false,
          supportsStrictMode: false,
        },
      },
      {
        id: "deepseek-v4.1-flash-1017",
        name: "DeepSeek V4.1 Flash 1017",
        reasoning: true,
        thinkingLevelMap: {
          off: "off",
          minimal: "minimal",
          low: "low",
          medium: "medium",
          high: "high",
          xhigh: "xhigh",
          max: "max",
        },
        input: ["text", "image"],
        cost,
        contextWindow,
        maxTokens,
        compat: {
          supportsDeveloperRole: false,
          supportsStore: false,
          supportsReasoningEffort: true,
          thinkingFormat: "openai",
        },
      },
    ],
  } satisfies Parameters<ExtensionAPI["registerProvider"]>[1];
  pi.registerProvider("remote-models", gateway);
  const keyPath = process.env.WORLDWALKER_REMOTE_API_KEY_FILE ||
    "/opt/worldwalker/credentials/remote-api.key";
  pi.registerProvider("remote-api", {
    ...gateway,
    name: "Remote API",
    api: "openai-responses",
    baseUrl: process.env.WORLDWALKER_REMOTE_API_URL || "https://remote.example.invalid/v1",
    apiKey: process.env.WORLDWALKER_REMOTE_API_KEY || (existsSync(keyPath) ? readFileSync(keyPath, "utf8").trim() : "WORLDWALKER_REMOTE_API_KEY"),
    models: gateway.models.filter(model => ["gpt-6-astra", "gpt-6.1-sol"].includes(model.id)),
  });

  const sglangModels = withCustomModels([
    { id: "qwen3.6-35b-a3b", name: "Qwen3.6-35B-A3B", port: 5002,
      url: process.env.VLN_SGLANG_35B_URL },
    { id: "qwen3.5-122b-a10b", name: "Qwen3.5-122B-A10B", port: 5001,
      url: process.env.VLN_SGLANG_122B_URL },
  ]);
  pi.registerProvider("sglang-local", {
    name: "SGLang Local",
    baseUrl: "http://127.0.0.1:5002/v1",
    apiKey: "local",
    api: "openai-completions",
    models: sglangModels.map(model => ({
      id: model.id, name: model.name,
      baseUrl: model.url || `http://127.0.0.1:${model.port}/v1`,
      reasoning: true,
      thinkingLevelMap: {
        minimal: null, low: null, medium: "medium",
        high: null, xhigh: null, max: null,
      },
      input: ["text", "image"], cost,
      contextWindow, maxTokens,
      compat: {
        toolResultFormat: "qwen",
        thinkingFormat: "chat-template",
        chatTemplateKwargs: {
          enable_thinking: { $var: "thinking.enabled" },
          preserve_thinking: true,
        },
        supportsDeveloperRole: false, supportsStore: false, supportsReasoningEffort: false,
      },
    })),
  });
}
