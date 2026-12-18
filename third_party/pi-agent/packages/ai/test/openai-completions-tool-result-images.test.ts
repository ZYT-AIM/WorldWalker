import { describe, expect, it } from "vitest";
import { convertMessages, stream } from "../src/api/openai-completions.ts";
import { getModel } from "../src/compat.ts";
import type {
	AssistantMessage,
	Context,
	Model,
	OpenAICompletionsCompat,
	ToolResultMessage,
	Usage,
} from "../src/types.ts";

const emptyUsage: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

const compat: Omit<Required<OpenAICompletionsCompat>, "deferredToolsMode"> & {
	deferredToolsMode?: OpenAICompletionsCompat["deferredToolsMode"];
} = {
	supportsStore: true,
	supportsDeveloperRole: true,
	supportsReasoningEffort: true,
	supportsUsageInStreaming: true,
	supportsFinishReason: true,
	maxTokensField: "max_completion_tokens",
	toolResultFormat: "separate",
	requiresToolResultName: false,
	requiresAssistantAfterToolResult: false,
	requiresThinkingAsText: false,
	requiresReasoningContentOnAssistantMessages: false,
	thinkingFormat: "openai",
	openRouterRouting: {},
	vercelGatewayRouting: {},
	chatTemplateKwargs: {},
	chatTemplateArgs: {},
	zaiToolStream: false,
	supportsThinkingTokenBudget: false,
	supportsStrictMode: true,
	requiresSingleSchemaArrayItems: false,
	supportsOpenAIGrammarTools: false,
	cacheControlFormat: "anthropic",
	sendSessionAffinityHeaders: false,
	sessionAffinityFormat: "openai",
	supportsLongCacheRetention: true,
};

function buildToolResult(toolCallId: string, timestamp: number): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName: "read",
		content: [
			{ type: "text", text: "Read image file [image/png]" },
			{ type: "image", data: "ZmFrZQ==", mimeType: "image/png" },
		],
		isError: false,
		timestamp,
	};
}

function buildEmptyToolResult(toolCallId: string, timestamp: number): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName: "bash",
		content: [{ type: "text", text: "" }],
		isError: false,
		timestamp,
	};
}

describe("openai-completions convertMessages", () => {
	it("batches tool-result images after consecutive tool results", () => {
		const { compat: _compat, ...baseModel } = getModel("openai", "gpt-4o-mini");
		const model: Model<"openai-completions"> = {
			...baseModel,
			api: "openai-completions",
			input: ["text", "image"],
		};

		const now = Date.now();
		const assistantMessage: AssistantMessage = {
			role: "assistant",
			content: [
				{ type: "toolCall", id: "tool-1", name: "read", arguments: { path: "img-1.png" } },
				{ type: "toolCall", id: "tool-2", name: "read", arguments: { path: "img-2.png" } },
			],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: emptyUsage,
			stopReason: "toolUse",
			timestamp: now,
		};

		const context: Context = {
			messages: [
				{ role: "user", content: "Read the images", timestamp: now - 2 },
				assistantMessage,
				buildToolResult("tool-1", now + 1),
				buildToolResult("tool-2", now + 2),
			],
		};

		const messages = convertMessages(model, context, compat);
		const roles = messages.map((message) => message.role);
		expect(roles).toEqual(["user", "assistant", "tool", "tool", "user"]);

		const imageMessage = messages[messages.length - 1];
		expect(imageMessage.role).toBe("user");
		expect(Array.isArray(imageMessage.content)).toBe(true);

		const imageParts = (imageMessage.content as Array<{ type?: string }>).filter(
			(part) => part?.type === "image_url",
		);
		expect(imageParts.length).toBe(2);
	});

	it("uses '(no tool output)' placeholder for empty tool results without images", () => {
		const { compat: _compat, ...baseModel } = getModel("openai", "gpt-4o-mini");
		const model: Model<"openai-completions"> = {
			...baseModel,
			api: "openai-completions",
			input: ["text", "image"],
		};

		const now = Date.now();
		const assistantMessage: AssistantMessage = {
			role: "assistant",
			content: [{ type: "toolCall", id: "tool-1", name: "bash", arguments: { command: "true" } }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: emptyUsage,
			stopReason: "toolUse",
			timestamp: now,
		};

		const context: Context = {
			messages: [
				{ role: "user", content: "Run the command", timestamp: now - 1 },
				assistantMessage,
				buildEmptyToolResult("tool-1", now + 1),
			],
		};

		const messages = convertMessages(model, context, compat);
		const toolMessage = messages.find((m) => m.role === "tool") as { role: "tool"; content: string } | undefined;
		expect(toolMessage).toBeTruthy();
		expect(toolMessage?.content).toBe("(no tool output)");
		expect(toolMessage?.content).not.toContain("see attached image");
	});
});

function qwenContext(results: ToolResultMessage[]): { model: Model<"openai-completions">; context: Context } {
	const model: Model<"openai-completions"> = {
		...getModel("openai", "gpt-4o-mini"),
		api: "openai-completions",
		provider: "sglang-local",
		id: "qwen-test",
		input: ["text", "image"],
		compat: { toolResultFormat: "qwen" },
	};
	return {
		model,
		context: {
			messages: [
				{ role: "user", content: "Observe", timestamp: 0 },
				{
					role: "assistant",
					content: results.map((result) => ({
						type: "toolCall",
						id: result.toolCallId,
						name: result.toolName,
						arguments: {},
					})),
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: emptyUsage,
					stopReason: "toolUse",
					timestamp: 1,
				},
				...results,
			],
		},
	};
}

describe("Qwen multimodal tool responses", () => {
	it("resolves the model compatibility flag in the actual request payload", async () => {
		const { model, context } = qwenContext([buildToolResult("tool-1", 2)]);
		let payload: unknown;
		const events = stream(model, context, {
			apiKey: "test",
			onPayload: (value) => {
				payload = value;
				throw new Error("payload captured; no network request");
			},
		});
		await events.result();
		expect(payload).toMatchObject({
			messages: [
				{ role: "user" },
				{ role: "assistant" },
				{
					role: "user",
					content: [
						{ type: "text", text: "<tool_response>\n" },
						{ type: "text", text: "Read image file [image/png]" },
						{ type: "image_url" },
						{ type: "text", text: "\n</tool_response>" },
					],
				},
			],
		});
	});
	it("preserves interleaved text and images without changing the session", () => {
		const result = buildToolResult("tool-1", 2);
		result.content.push({ type: "text", text: "between" }, { type: "image", mimeType: "image/jpeg", data: "second" });
		const { model, context } = qwenContext([result]);
		const original = structuredClone(context);
		const messages = convertMessages(model, context, { ...compat, toolResultFormat: "qwen" });
		expect(messages.map((message) => message.role)).toEqual(["user", "assistant", "user"]);
		expect(messages[2].content).toEqual([
			{ type: "text", text: "<tool_response>\n" },
			{ type: "text", text: "Read image file [image/png]" },
			{ type: "image_url", image_url: { url: "data:image/png;base64,ZmFrZQ==" } },
			{ type: "text", text: "between" },
			{ type: "image_url", image_url: { url: "data:image/jpeg;base64,second" } },
			{ type: "text", text: "\n</tool_response>" },
		]);
		expect(context).toEqual(original);
	});
	it("groups consecutive image-only and text-only results in order", () => {
		const image = buildToolResult("tool-1", 2);
		image.content = image.content.filter((block) => block.type === "image");
		const text = buildEmptyToolResult("tool-2", 3);
		text.content = [{ type: "text", text: "ok" }];
		const { model, context } = qwenContext([image, text]);
		const messages = convertMessages(model, context, { ...compat, toolResultFormat: "qwen" });
		expect(messages.map((message) => message.role)).toEqual(["user", "assistant", "user"]);
		expect(messages[2].content).toEqual([
			{ type: "text", text: "<tool_response>\n" },
			{ type: "image_url", image_url: { url: "data:image/png;base64,ZmFrZQ==" } },
			{ type: "text", text: "\n</tool_response>" },
			{ type: "text", text: "\n<tool_response>\n" },
			{ type: "text", text: "ok" },
			{ type: "text", text: "\n</tool_response>" },
		]);
	});
	it("preserves whitespace for text-only results", () => {
		const text = buildEmptyToolResult("tool-1", 2);
		text.content = [{ type: "text", text: "ok\n" }];
		const { model, context } = qwenContext([text]);
		const messages = convertMessages(model, context, { ...compat, toolResultFormat: "qwen" });
		expect(messages[2]).toEqual({
			role: "user",
			content: [
				{ type: "text", text: "<tool_response>\n" },
				{ type: "text", text: "ok\n" },
				{ type: "text", text: "\n</tool_response>" },
			],
		});
	});
});
