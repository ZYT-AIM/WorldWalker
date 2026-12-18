import { Buffer } from "node:buffer";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { Type } from "@earendil-works/pi-ai";
import { defineTool } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";

const REQUEST_TIMEOUT_MS = 10_000;
function asRecord(value: unknown): Record<string, unknown> {
	return value !== null && typeof value === "object"
		? (value as Record<string, unknown>)
		: {};
}

function stringValue(value: unknown): string {
	return typeof value === "string" ? value : "";
}

function numberValue(value: unknown): number {
	return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

async function fetchWithTimeout(
	url: string,
	signal?: AbortSignal,
	init: RequestInit = {},
): Promise<Response> {
	const controller = new AbortController();
	let timedOut = false;
	const onAbort = () => controller.abort(signal?.reason);
	if (signal?.aborted) onAbort();
	else signal?.addEventListener("abort", onAbort, { once: true });
	const timer = setTimeout(() => {
		timedOut = true;
		controller.abort();
	}, REQUEST_TIMEOUT_MS);

	try {
		return await fetch(url, { ...init, signal: controller.signal });
	} catch (error) {
		if (timedOut) throw new Error(`VLN 请求超时：${url}`);
		throw error;
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener("abort", onAbort);
	}
}

async function checkedFetch(
	url: string,
	signal?: AbortSignal,
	init: RequestInit = {},
): Promise<Response> {
	const response = await fetchWithTimeout(url, signal, init);
	if (!response.ok) {
		throw new Error(`VLN 服务请求失败：HTTP ${response.status}，地址：${url}`);
	}
	return response;
}

async function readMap(
	baseUrl: string,
	signal?: AbortSignal,
): Promise<{
	bytes: Buffer;
	data: string;
	mimeType: "image/jpeg";
	sceneName: string;
	headingDegrees: number;
}> {
	const response = await checkedFetch(new URL("/vln-map-snapshot", baseUrl).toString(), signal);
	const payload: unknown = await response.json();
	const result = asRecord(payload);
	if (result.ok !== true) throw new Error(stringValue(result.err) || "VLN 服务当前没有俯视地图");
	const encoded = stringValue(result.image_data);
	const prefix = "data:image/jpeg;base64,";
	if (!encoded.startsWith(prefix)) throw new Error("VLN 服务返回了无效的俯视地图数据");
	const data = encoded.slice(prefix.length);
	const bytes = Buffer.from(data, "base64");
	if (bytes.length === 0) throw new Error("VLN 服务当前没有俯视地图");
	return {
		bytes,
		data,
		mimeType: "image/jpeg",
		sceneName: stringValue(result.scene_name),
		headingDegrees: numberValue(result.map_heading_deg),
	};
}

export function validateLocalInstruction(value: string): string {
	const instruction = value.trim().replace(/\s+/g, " ");
	if (!instruction) throw new Error("instruction 不能为空");
	if (instruction.length > 120) {
		throw new Error("instruction 过长；请提供一条简洁的移动指令");
	}
	return instruction;
}

function conciseNumber(value: number, fractionDigits: number): string {
	return value.toFixed(fractionDigits).replace(/\.?0+$/, "");
}

export function describeMapHeading(degrees: number): string {
	const normalized = ((degrees % 360) + 360) % 360;
	const directions = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"];
	const direction = directions[Math.round(normalized / 45) % directions.length];
	return `${direction}（${conciseNumber(normalized, 1)}°）`;
}

export function describeBearing(distance: number, bearing: number): string {
	if (distance < 0.005) return "无（未发生平面位移）";
	const angle = Math.abs(bearing);
	if (angle < 0.05) return "正前方（0°）";
	if (angle >= 179.95) return "正后方（180°）";
	if (Math.abs(angle - 90) < 0.05) return bearing > 0 ? "正右方（90°）" : "正左方（90°）";
	const side = bearing > 0 ? "右" : "左";
	const half = angle < 90 ? "前方" : "后方";
	return `${side}${half}（${conciseNumber(angle, 1)}°）`;
}

export function describeTurn(yaw: number): string {
	const angle = Math.abs(yaw);
	if (angle < 0.05) return "无转向（0°）";
	if (angle >= 179.95) return "掉头 180°";
	const direction = yaw > 0 ? "右转" : "左转";
	return `${direction} ${conciseNumber(angle, 1)}°`;
}

export function createMapTool(cwd: string) {
  const baseUrl = process.env.PI_VLN_URL || "http://127.0.0.1:5000";
  const mapDir = resolve(cwd, "map");
	return defineTool({
		name: "vln_map",
		label: "查看 VLN 俯视地图",
		description:
			`将当前 VLN 俯视地图保存到调用方指定的路径并返回图片。地图包含本回合已走轨迹、当前位置的蓝色朝向箭头和沿当前朝向的一米黄色标尺。`,
		promptSnippet: "查看 VLN 当前俯视地图、历史轨迹和指南针朝向",
		parameters: Type.Object({
			save_path: Type.String({
				description: `地图保存路径，不限制目录、相对或绝对路径。建议例如保存为 ${mapDir}/map-001.jpg。`,
			}),
		}),
		renderCall(args, theme) {
			return new Text(
				`${theme.fg("toolTitle", theme.bold("vln_map"))}\n${theme.fg("muted", "保存路径：")}${theme.fg("accent", args.save_path)}`,
				0,
				0,
			);
		},
		executionMode: "sequential",
		async execute(_toolCallId, params, signal) {
			const frame = await readMap(baseUrl, signal);
			const savedPath = resolve(cwd, params.save_path);
			await mkdir(dirname(savedPath), { recursive: true });
			await writeFile(savedPath, frame.bytes);
			const sceneName = frame.sceneName;
			return {
				content: [
					{
						type: "text" as const,
						text: [
							`场景名：${sceneName}`,
							`当前地图已保存到 ${savedPath}。`,
							"地图指南针：上=北（0°），右=东（90°），下=南（180°），左=西（270°）。",
							`当前位置箭头朝向：${describeMapHeading(frame.headingDegrees)}；方位角从北开始顺时针计算。`,
							"地图标记：蓝色箭头=当前位置与朝向；浅蓝线=本回合已走轨迹；黄色线段=沿当前位置朝向的一米标尺。",
						].join("\n"),
					},
					{ type: "image" as const, data: frame.data, mimeType: frame.mimeType },
				],
				details: {
					savedPath,
					sceneName,
					mapHeadingDegrees: frame.headingDegrees,
				},
			};
		},
	});
}
