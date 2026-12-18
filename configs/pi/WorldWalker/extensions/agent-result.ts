import { randomUUID } from "node:crypto";
import type { ExtensionAPI, AgentEndEvent } from "@earendil-works/pi-coding-agent";

type Binding = {
  backend: string;
  scene: string;
  episode_id: string;
  episode_generation: number;
};

export default function (pi: ExtensionAPI) {
  // Interactive PTYs opt in. Batch scoring remains owned by the evaluator.
  if (process.env.PI_VLN_INTERACTIVE !== "1" || process.env.VLN_BATCH_TOKEN) return;
  const base = process.env.PI_VLN_URL || "http://127.0.0.1:5000";
  let binding: Binding | undefined;
  let runId = "";
  let navigated = false;
  let end: AgentEndEvent | undefined;
  const options = () => ({
    headers: { "X-VLN-Control-Source": "pi-agent" },
    signal: AbortSignal.timeout(5000),
  });

  pi.on("input", async (event, ctx) => {
    if (event.source !== "interactive" || event.streamingBehavior) return;
    const response = await fetch(new URL("/status?since=999999999", base), options()).catch(() => undefined);
    if (!response?.ok) return;
    const status = await response.json() as Binding & { instruction: string };
    const text = event.text.trim();
    const instruction = status.instruction?.trim();
    const sourceInstruction = instruction?.replace(/\n\n参考图的路径是 reference\.png$/, "");
    if (!instruction || sourceInstruction === instruction || (text !== instruction && text !== sourceInstruction)) return;
    try {
      const url = new URL("/terminal", base);
      if (process.env.PI_VLN_VIEW_SETTING) url.searchParams.set("view", process.env.PI_VLN_VIEW_SETTING);
      const prepared = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(10000),
        body: JSON.stringify({ op: "prepare_task", cwd: ctx.cwd, instruction: event.text,
          scene: status.scene, episode_id: status.episode_id, episode_generation: status.episode_generation }),
      });
      const task = await prepared.json() as { ok: boolean; instruction?: string; err?: string };
      if (!prepared.ok || !task.ok || !task.instruction) throw new Error(task.err || "参考图准备失败");
      return { action: "transform", text: task.instruction };
    } catch (error) {
      ctx.ui.notify(`参考图准备失败，任务尚未发送：${String(error)}`, "error");
      return { action: "handled" };
    }
  });

  pi.on("agent_start", async () => {
    if (runId) { end = undefined; return; }
    binding = undefined;
    runId = randomUUID();
    navigated = false;
    end = undefined;
    try {
      const response = await fetch(new URL("/status?since=999999999", base), options());
      if (!response.ok) return;
      const status = await response.json() as Binding;
      if (Number.isInteger(status.episode_generation)) binding = status;
    } catch { /* A missing console must not interfere with the agent. */ }
  });
  pi.on("tool_execution_start", (event) => {
    if (["vln_observe", "vln_map", "vln_move"].includes(event.toolName)) navigated = true;
  });
  pi.on("agent_end", (event) => { end = event; });
  // agent_end also fires before automatic retries/continuations. Only settle
  // publishes, and an error, abort, length or unfinished tool call never scores.
  pi.on("agent_settled", async (_event, ctx) => {
    const last = end?.messages.filter((message) => message.role === "assistant").at(-1);
    const bound = binding;
    const id = runId;
    const touched = navigated;
    binding = undefined;
    runId = "";
    end = undefined;
    navigated = false;
    if (!touched || !bound || !last || last.role !== "assistant" || last.stopReason !== "stop") return;
    const url = new URL("/cmd", base);
    url.searchParams.set("do", "agent_result");
    url.searchParams.set("run_id", id);
    for (const key of ["backend", "scene", "episode_id", "episode_generation"] as const) {
      url.searchParams.set(key, String(bound[key]));
    }
    try {
      const response = await fetch(url, options());
      const text = await response.text();
      if (!response.ok || text !== "ok") throw new Error(text);
    } catch (error) {
      ctx.ui.notify(`最终导航判定未记录：${String(error)}`, "warning");
    }
  });
}
