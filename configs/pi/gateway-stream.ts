import { streamSimple } from "../../third_party/pi-agent/packages/ai/dist/compat.js";
import { clampMaxTokensToContext } from "../../third_party/pi-agent/packages/ai/dist/api/simple-options.js";
import { limitHistoricalImages } from "../../third_party/pi-agent/packages/ai/dist/utils/image-history.js";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export const streamGateway: NonNullable<
  Parameters<ExtensionAPI["registerProvider"]>[1]["streamSimple"]
> = (model, context, options) => {
  const requestContext = model.provider === "remote-api" ||
    (model.provider === "remote-models" && model.id.startsWith("gpt-"))
    ? { ...context, messages: limitHistoricalImages(context.messages, undefined, 12) }
    : context;
  if (model.provider === "remote-api") {
    return streamSimple(model, requestContext, {
      ...options,
      maxTokens: clampMaxTokensToContext(model, context, options?.maxTokens ?? model.maxTokens),
      async onPayload(value, selectedModel) {
        const payload = value as Record<string, any>;
        if (!context.systemPrompt?.trim()) {
          throw new Error("remote-api requires an explicit system prompt for Responses instructions");
        }
        const request = {
          ...payload,
          instructions: context.systemPrompt,
          input: payload.input.filter((item: Record<string, any>) =>
            item.role !== "system" && item.role !== "developer"),
          ...(payload.reasoning && { reasoning: { ...payload.reasoning, summary: "detailed" } }),
        };
        return (await options?.onPayload?.(request, selectedModel)) ?? request;
      },
    });
  }
  if (model.provider === "remote-models" && model.id === "deepseek-v4.1-flash-1017") {
    return streamSimple(model, context, {
      ...options,
      async onPayload(value, selectedModel) {
        const payload = value as Record<string, any>;
        const request = { ...payload, reasoning_effort: payload.reasoning_effort === "off" ? "none" : (payload.reasoning_effort ?? "none") };
        return (await options?.onPayload?.(request, selectedModel)) ?? request;
      },
    });
  }
  return streamSimple(model, requestContext, options);
};
