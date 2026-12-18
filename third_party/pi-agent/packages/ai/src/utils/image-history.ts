import type { ImageContent, Message, TextContent } from "../types.ts";

const GPT_IMAGE_HISTORY_THRESHOLD = 50;
const GPT_IMAGE_HISTORY_KEEP_RECENT = 10;
const IMAGE_PATH_ARGUMENT_KEYS = ["save_path", "path", "reference_image_path", "image_path", "output_path"];
const LOCAL_IMAGE_PATH_PATTERN = /\/[^\s"'<>，。]+?\.(?:jpe?g|png|webp|gif|bmp)/i;

function recordValue(value: unknown): Record<string, unknown> | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: undefined;
}

function imagePathFromRecord(value: unknown): string | undefined {
	const record = recordValue(value);
	if (!record) return undefined;
	for (const key of ["savedPath", "imagePath", "outputPath", ...IMAGE_PATH_ARGUMENT_KEYS]) {
		const candidate = record[key];
		if (typeof candidate === "string" && LOCAL_IMAGE_PATH_PATTERN.test(candidate)) return candidate;
	}
	return undefined;
}

function imagePathFromText(content: Array<TextContent | ImageContent>): string | undefined {
	for (const block of content) {
		if (block.type !== "text") continue;
		const match = block.text.match(LOCAL_IMAGE_PATH_PATTERN);
		if (match) return match[0];
	}
	return undefined;
}

export function limitHistoricalImages(
	messages: Message[],
	threshold = GPT_IMAGE_HISTORY_THRESHOLD,
	keepRecent = GPT_IMAGE_HISTORY_KEEP_RECENT,
): Message[] {
	const imageCount = messages.reduce((total, message) => {
		if (message.role === "user" && Array.isArray(message.content)) {
			return total + message.content.filter((block) => block.type === "image").length;
		}
		if (message.role === "toolResult") {
			return total + message.content.filter((block) => block.type === "image").length;
		}
		return total;
	}, 0);
	if (imageCount < threshold) return messages;

	const toolCallImagePaths = new Map<string, string>();
	for (const message of messages) {
		if (message.role !== "assistant") continue;
		for (const block of message.content) {
			if (block.type !== "toolCall") continue;
			const path = imagePathFromRecord(block.arguments);
			if (path) toolCallImagePaths.set(block.id, path);
		}
	}

	let imagesToRemove = Math.max(0, imageCount - Math.max(0, keepRecent));
	return messages.map((message) => {
		if (imagesToRemove === 0) return message;
		if (message.role !== "toolResult" && (message.role !== "user" || !Array.isArray(message.content))) {
			return message;
		}

		const content = message.content as Array<TextContent | ImageContent>;
		const path =
			(message.role === "toolResult" ? imagePathFromRecord(message.details) : undefined) ??
			imagePathFromText(content) ??
			(message.role === "toolResult" ? toolCallImagePaths.get(message.toolCallId) : undefined);
		let changed = false;
		const limitedContent = content.map((block): TextContent | ImageContent => {
			if (block.type !== "image" || imagesToRemove === 0) return block;
			imagesToRemove -= 1;
			changed = true;
			return {
				type: "text",
				text: `[历史图片已从本次请求中删除，文件仍保留；当前仅保留最近 ${keepRecent} 张图片。原图片路径：${path ?? "未记录"}]`,
			};
		});
		return changed ? { ...message, content: limitedContent } : message;
	});
}
