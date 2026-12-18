import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const piIdentity = "You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.";
const worldWalkerIdentity = "你是由卓驭科技开发的智能体 WorldWalker，擅长具身导航和编程。你通过观察场景、执行导航动作、读取文件、执行命令、编辑代码和编写新文件来帮助用户完成任务。";
const piDocsHeading = "\n\nPi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, skills, or TUI):";
const piDocsLastLine = "- Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)";

export function customizeDefaultPiPrompt(prompt: string, customPrompt?: string): string {
  if (customPrompt || !prompt.startsWith(piIdentity + "\n\n")) return prompt;

  const remainder = prompt.slice(piIdentity.length);
  const docsStart = remainder.indexOf(piDocsHeading);
  if (docsStart === -1) return worldWalkerIdentity + remainder;

  const listStart = docsStart + piDocsHeading.length;
  const docsEnd = remainder.indexOf("\n" + piDocsLastLine + "\n", listStart);
  // The pinned SDK's documentation block is a contiguous Markdown list.
  if (docsEnd === -1 || !/^(?:\n- [^\n]+)+$/.test(remainder.slice(listStart, docsEnd))) {
    return worldWalkerIdentity + remainder;
  }
  return worldWalkerIdentity + remainder.slice(0, docsStart) + remainder.slice(docsEnd + 1 + piDocsLastLine.length);
}

export default function registerWorldWalkerSystemPrompt(pi: ExtensionAPI) {
  pi.on("before_agent_start", (event) => {
    const systemPrompt = customizeDefaultPiPrompt(event.systemPrompt, event.systemPromptOptions.customPrompt);
    if (systemPrompt !== event.systemPrompt) return { systemPrompt };
  });
}
