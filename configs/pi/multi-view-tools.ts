import { mkdir, open, readdir, rmdir, unlink } from "node:fs/promises";
import { resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { stripVTControlCharacters } from "node:util";
import { Type } from "../../third_party/pi-agent/packages/ai/dist/index.js";
import { defineTool, type ExtensionAPI, type ToolDefinition } from "../../third_party/pi-agent/packages/coding-agent/dist/index.js";
import { getCapabilities, getImageDimensions, imageFallback, Text } from "../../third_party/pi-agent/packages/tui/dist/index.js";
import {
  createMapTool, describeBearing, describeTurn, validateLocalInstruction,
} from "../../third_party/pi-agent/.pi/extensions/vln-console.ts";

const fourDirections = ["front", "left", "back", "right"] as const;
const labels = { front: "前", left: "左", back: "后", right: "右" };
type Setting = "single-view" | "three-view" | "four-view";
const imagePrefix = "data:image/jpeg;base64,";
const base = () => process.env.PI_VLN_URL || "http://127.0.0.1:5000";
const headers = { "x-vln-control-source": "pi-agent" };

type View = typeof fourDirections[number];
type Source = { scene: string; episode_id: string; seq: number; episode_generation: number };
type Snapshot = { ok: boolean; err?: string; source: Source; hfov: number;
  views: { view: View; image_data: string }[] };
type Status = Source & { status: string; result: string; since: number;
  motion: { dist: number; bearing: number; yaw: number; steps: number };
  events: { t: string; text: string }[] };

type ObservationFilesystem = {
  mkdir(path: string, options: { recursive: boolean }): Promise<unknown>;
  readdir(path: string): Promise<string[]>;
  writeFile(path: string, data: Buffer, options: { flag: "wx" }): Promise<unknown>;
  unlink(path: string): Promise<unknown>;
  rmdir(path: string): Promise<unknown>;
};

const localFilesystem: ObservationFilesystem = {
  mkdir, readdir, unlink, rmdir,
  async writeFile(path, data) {
    const handle = await open(path, "wx");
    try {
      try { await handle.writeFile(data); } finally { await handle.close(); }
    } catch (error) {
      await unlink(path).catch(() => {});
      throw error;
    }
  },
};

async function request(path: string, signal?: AbortSignal, timeout = 10000, init: RequestInit = {}) {
  const deadline = AbortSignal.timeout(timeout);
  return fetch(new URL(path, base()), {
    ...init, headers: { ...headers, ...init.headers },
    signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
  });
}

async function status(since: number, signal?: AbortSignal): Promise<Status> {
  const response = await request("/status?since=" + since, signal);
  if (!response.ok) throw new Error("无法读取导航状态");
  return response.json();
}

async function command(params: Record<string, string>, signal?: AbortSignal) {
  const response = await request("/cmd?" + new URLSearchParams(params), signal);
  const text = await response.text();
  if (!response.ok || text.trim() !== "ok") throw new Error(text || "导航命令失败");
}

async function clearReference(signal?: AbortSignal) {
  const response = await request("/react-reference", signal, 10000, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ kind: "clear" }),
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error("无法准备纯文字移动");
}

async function observe(setting: Setting, views: readonly View[], title: string, signal?: AbortSignal) {
  // Match the controller snapshot timeout.
  const timeout = process.env.VLN_BATCH_TOOL_SETTING === setting ? 235000 : 120000;
  const response = await request("/four-view-snapshot?setting=" + setting, signal, timeout);
  const snapshot: Snapshot = await response.json();
  if (!response.ok || !snapshot.ok) throw new Error(snapshot.err || `无法读取${title}视角观察`);
  if ((setting !== "single-view" && snapshot.hfov !== 90) || snapshot.views.length !== views.length
      || snapshot.views.some((item, i) => item.view !== views[i] || !item.image_data.startsWith(imagePrefix))) {
    throw new Error(`${title}视角观察的顺序或图像无效`);
  }
  return snapshot;
}

async function allocateObservationDirectory(cwd: string, filesystem: ObservationFilesystem) {
  const root = resolve(cwd, "observation");
  await filesystem.mkdir(root, { recursive: true });
  const names = await filesystem.readdir(root);
  let next = names.reduce((max, name) => Math.max(max,
    Number(/^observation-(\d+)(?:[-.].*)?$/i.exec(name)?.[1] || 0)), 0) + 1;
  while (true) {
    const directory = resolve(root, "observation-" + String(next++).padStart(3, "0"));
    try {
      await filesystem.mkdir(directory, { recursive: false });
      return directory;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
  }
}

async function save(snapshot: Snapshot, cwd: string, filesystem: ObservationFilesystem, saveDir?: string) {
  const directory = saveDir === undefined ? await allocateObservationDirectory(cwd, filesystem) : resolve(cwd, saveDir);
  if (saveDir !== undefined) await filesystem.mkdir(directory, { recursive: true });
  const savedPaths: Partial<Record<View, string>> = {};
  const content: ({ type: "text"; text: string } | { type: "image"; data: string; mimeType: string })[] = [];
  try {
    for (const item of snapshot.views) {
      const file = resolve(directory, item.view + ".jpg");
      const data = item.image_data.slice(imagePrefix.length);
      await filesystem.writeFile(file, Buffer.from(data, "base64"), { flag: "wx" });
      savedPaths[item.view] = file;
      content.push({ type: "text", text: labels[item.view] + "（" + item.view + "） " + file },
        { type: "image", data, mimeType: "image/jpeg" });
    }
  } catch (error) {
    await Promise.allSettled(Object.values(savedPaths).map(file => filesystem.unlink(file)));
    if (saveDir === undefined) await filesystem.rmdir(directory).catch(() => {});
    throw error;
  }
  return { content, savedDir: directory, savedPath: savedPaths.front, savedPaths };
}

const renderObservationResult: NonNullable<ToolDefinition["renderResult"]> =
  (result, _options, theme, context) => {
    const inlineImages = context.showImages && getCapabilities().images;
    const lines: string[] = [];
    for (const block of result.content) {
      if (block.type === "text") {
        lines.push(stripVTControlCharacters(block.text).replace(/\r/g, ""));
      } else if (block.type === "image" && !inlineImages) {
        lines.push(imageFallback(block.mimeType, getImageDimensions(block.data, block.mimeType) ?? undefined));
      }
    }
    return new Text(theme.fg("toolOutput", lines.join("\n")), 0, 0);
  };

export default function registerMultiView(pi: ExtensionAPI, setting: Setting, {
  cwd = process.cwd(), filesystem = localFilesystem, enableMap = process.env.VLN_FOUR_VIEW_ENABLE_MAP === "1",
}: { cwd?: string; filesystem?: ObservationFilesystem; enableMap?: boolean } = {}) {
  const single = setting === "single-view";
  const views = single ? ["front"] as const
    : setting === "four-view" ? fourDirections : ["front", "left", "right"] as const;
  const title = single ? "单" : setting === "four-view" ? "四" : "三";
  const count = single ? "一" : title;
  const directions = views.map(view => labels[view]).join("、");
  const names = views.slice(0, -1).join("、") + " 或 right";
  let latest: Source | undefined;
  if (enableMap) {
    pi.registerTool(createMapTool(cwd));
  }
  pi.registerTool(defineTool({
    name: "vln_observe", label: "观察 VLN 场景",
    description: single ? "返回并保存当前原始前视图。" : `从同一位置返回${directions}${count}张 90° 图片，并保存到同一个目录。`,
    promptSnippet: `查看 VLN 当前${directions}画面`,
    parameters: Type.Object({
      save_dir: Type.Optional(Type.String({ minLength: 1, description: `${count}张 JPEG 的保存目录。省略时在 observation 下自动新建编号目录。` })),
    }, { additionalProperties: false }),
    renderCall(args, theme) {
      return new Text(theme.fg("toolTitle", theme.bold("vln_observe")) + "\n" +
        theme.fg("muted", "保存目录：") + theme.fg("accent", args.save_dir || "自动创建"), 0, 0);
    },
    renderResult: renderObservationResult,
    executionMode: "sequential",
    async execute(_id, params, signal) {
      const snapshot = await observe(setting, views, title, signal);
      const images = await save(snapshot, cwd, filesystem, params.save_dir);
      latest = snapshot.source;
      return {
        content: images.content,
        details: { source: latest, savedDir: images.savedDir, savedPath: images.savedPath, savedPaths: images.savedPaths },
      };
    },
  }));

  const coordinate = Type.Integer({ minimum: 0, maximum: 1000 });
  pi.registerTool(defineTool({
    name: "vln_move", label: "执行 VLN 移动",
    description: `根据最近一次有效的${title}视角观察执行一条移动指令，并自动保存和返回终态${count}张图。`
      + (single ? "point 使用前视图坐标。" : `传 point 时必须同时传 view（${names}）。`)
      + "正对和原地旋转只传 instruction。",
    promptSnippet: "执行一次基于当前画面的移动",
    parameters: Type.Object({
      instruction: Type.String({ minLength: 1, maxLength: 120, description: `一条简短的中文移动指令，可指向${count}张图中直接可见的单一目标。` }),
      ...(single ? {} : { view: Type.Optional(Type.Union(views.map(view => Type.Literal(view)),
        { description: "point 所在的图像方向。" })) }),
      point: Type.Optional(Type.Tuple([coordinate, coordinate], { description: "所选图内 0–1000 的整数坐标 [x,y]，应为同帧可走地面。" })),
    }, { additionalProperties: false }),
    renderCall(args, theme) {
      const fields = [
        ["移动指令：", args.instruction], ["view: ", args.view],
        ["point: ", args.point?.join(", ")],
      ];
      return new Text([theme.fg("toolTitle", theme.bold("vln_move")), ...fields
        .filter(([, value]) => value !== undefined)
        .map(([name, value]) => theme.fg("muted", name!) + theme.fg("accent", value!))].join("\n"), 0, 0);
    },
    renderResult: renderObservationResult,
    executionMode: "sequential",
    async execute(_id, params, signal, onUpdate) {
      const { point, view } = params;
      const instruction = validateLocalInstruction(params.instruction);
      if ((point !== undefined || view !== undefined)
        && /^(?:请\s*)?(?:正对|原地\s*(?:向?\s*[左右]\s*)?旋?转)/.test(instruction)) {
        throw new Error("正对和原地旋转只传 instruction，请去掉 point 和 view 后重试。");
      }
      if (!single && point && view === undefined) {
        throw new Error(`vln_move 传入 point 时必须同时传 view，请指定 ${names} 后重试。`);
      }
      if (!latest) throw new Error("请先调用 vln_observe");
      const source = latest;
      const before = await status(Number.MAX_SAFE_INTEGER, signal);
      if (before.status === "running" || before.status === "loading") throw new Error("VLN 正在执行另一条指令");
      if (Object.keys(source).some(key => before[key as keyof Source] !== source[key as keyof Source])) {
        latest = undefined;
        throw new Error(`${title}视角观察已过期，请重新调用 vln_observe`);
      }

      if (point) {
        await command({ do: "view_point_move", setting, view: single ? "front" : view!, instruction,
          x: String(point[0]), y: String(point[1]), scene: source.scene,
          episode_id: source.episode_id, seq: String(source.seq),
          episode_generation: String(source.episode_generation) }, signal);
      } else {
        await clearReference(signal);
        await command({ do: "start", instruction }, signal);
      }
      latest = undefined;
      onUpdate?.({ content: [{ type: "text", text: "VLN 正在执行。" }], details: {} });
      let cursor = before.since;
      let accepted = false;
      let outcome = "";
      let stopReason = "";
      let settled: Status | undefined;
      const deadline = Date.now() + 600000;
      try {
        while (Date.now() < deadline) {
          await delay(250, undefined, { signal });
          const current = await status(cursor, signal);
          cursor = current.since;
          for (const event of current.events) {
            if (event.t === "instr" && event.text === instruction) accepted = true;
            if (event.t === "err") {
              accepted = true;
              outcome = event.text;
            }
            if (event.t === "done") stopReason = event.text.split(" · 本次", 1)[0].trim().replace(/^模型调用 stop：/, "");
          }
          if (accepted && ["done", "stopped", "error"].includes(current.status)) {
            settled = current;
            break;
          }
        }
        if (!settled) throw new Error("VLN 移动未能在 600 秒内结束");
      } catch (error) {
        await command({ do: "stop" }).catch(() => {});
        throw error;
      }
      const snapshot = await observe(setting, views, title, signal);
      const images = await save(snapshot, cwd, filesystem);
      latest = snapshot.source;
      const motion = settled.motion;
      const reason = outcome || stopReason;
      const summary = [
        "VLN 移动结束：",
        "- 状态：" + ({ done: "已完成", stopped: "已停止", error: "执行出错" }[settled.status] || settled.status),
        ...(reason ? ["- 停止原因：" + reason] : []),
        "- 位移距离：" + Number(Math.max(0, motion.dist).toFixed(2)) + " 米",
        "- 位移方向：" + describeBearing(motion.dist, motion.bearing),
        "- 朝向变化：" + describeTurn(motion.yaw),
        `已自动获取终态${title}视角画面，可直接据此决定下一步。`,
        "- 自动观察已保存：" + images.savedDir,
      ].join("\n");
      return {
        content: [{ type: "text", text: summary }, ...images.content],
        details: { status: settled.status, outcome, stopReason, motion, source: latest,
          savedDir: images.savedDir, savedPath: images.savedPath, savedPaths: images.savedPaths },
      };
    },
  }));
}
