import { describe, expect, it } from "vitest";
import { stream as streamResponses } from "../src/api/openai-responses.ts";
import { convertResponsesMessages } from "../src/api/openai-responses-shared.ts";
import type { AssistantMessage, Context, Model, ToolResultMessage, Usage } from "../src/types.ts";

const usage: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function model(id: string, provider = "remote-models"): Model<"openai-responses"> {
	return {
		id,
		name: id,
		api: "openai-responses",
		provider,
		baseUrl: "https://example.invalid/v1",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 272000,
		maxTokens: 128000,
	};
}

function imageHistory(count: number): Context {
	const messages: Context["messages"] = [];
	for (let index = 0; index < count; index++) {
		const toolCallId = `observe-${index}`;
		const path = `/workspace/observation/observation-${String(index).padStart(3, "0")}.jpg`;
		const assistant: AssistantMessage = {
			role: "assistant",
			content: [
				{
					type: "toolCall",
					id: toolCallId,
					name: "vln_observe",
					arguments: { save_path: path },
				},
			],
			api: "openai-responses",
			provider: "remote-models",
			model: "gpt-6-astra",
			usage,
			stopReason: "toolUse",
			timestamp: index * 2,
		};
		const result: ToolResultMessage = {
			role: "toolResult",
			toolCallId,
			toolName: "vln_observe",
			content: [
				{ type: "text", text: "当前观察画面。" },
				{ type: "image", data: `image-${index}`, mimeType: "image/jpeg" },
			],
			details: { savedPath: path },
			isError: false,
			timestamp: index * 2 + 1,
		};
		messages.push(assistant, result);
	}
	return { messages };
}

describe("Astra Responses image history retention", () => {
	const astra = model("gpt-6-astra");
	const providers = new Set<string>();
	const imageCount = (value: unknown) => (JSON.stringify(value).match(/"type":"input_image"/g) ?? []).length;

	it.each(["gpt-6-astra", "gpt-6.1-sol"])("requests detailed summaries for %s", async (id) => {
		let payload: unknown;
		await streamResponses(
			{ ...astra, id },
			{ messages: [] },
			{
				apiKey: "fixture",
				reasoningEffort: "medium",
				onPayload(value) {
					payload = value;
					throw new Error("captured before network request");
				},
			},
		).result();
		expect(payload).toMatchObject({ reasoning: { effort: "medium", summary: "detailed" } });
	});

	it.each([50, 51, 90])("keeps the newest ten of %i tool images and leaves the session intact", (count) => {
		const context = imageHistory(count);
		const original = structuredClone(context);
		const converted = convertResponsesMessages(astra, context, providers);
		const serialized = JSON.stringify(converted);
		expect(imageCount(converted)).toBe(10);
		expect(serialized.match(/历史图片已从本次请求中删除/g)).toHaveLength(count - 10);
		expect(serialized).toContain("原图片路径：/workspace/observation/observation-000.jpg");
		expect(serialized).toContain(`data:image/jpeg;base64,image-${count - 10}`);
		expect(serialized).not.toContain(`data:image/jpeg;base64,image-${count - 11}`);
		expect(context).toEqual(original);
	});

	it.each(["gpt-6-astra", "gpt-6.1-sol"])("retains the gateway image limit for %s on Responses", (id) => {
		const context = imageHistory(51);
		const original = structuredClone(context);
		expect(imageCount(convertResponsesMessages({ ...astra, id }, context, providers))).toBe(10);
		expect(context).toEqual(original);
	});

	it("preserves images below the threshold and on other providers or models", () => {
		expect(imageCount(convertResponsesMessages(astra, imageHistory(49), providers))).toBe(49);
		for (const other of [
			{ ...astra, provider: "openai" },
			{ ...astra, provider: "other-gateway" },
			{ ...astra, id: "other-model" },
		]) {
			expect(imageCount(convertResponsesMessages(other, imageHistory(51), providers))).toBe(51);
		}
	});

	it("counts user and tool images together and retains fallback file paths", () => {
		const context = imageHistory(49);
		const result = context.messages[1] as ToolResultMessage;
		delete result.details;
		context.messages.unshift({
			role: "user",
			content: [
				{ type: "text", text: "Original image: /workspace/user.jpg" },
				{ type: "image", data: "user-image", mimeType: "image/jpeg" },
			],
			timestamp: 0,
		});
		const original = structuredClone(context);
		const converted = convertResponsesMessages(astra, context, providers);
		expect(imageCount(converted)).toBe(10);
		expect(JSON.stringify(converted)).toContain("原图片路径：/workspace/user.jpg");
		expect(JSON.stringify(converted)).toContain("原图片路径：/workspace/observation/observation-000.jpg");
		expect(context).toEqual(original);
	});
});
