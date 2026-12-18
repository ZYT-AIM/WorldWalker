import { realpathSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default async function (pi: ExtensionAPI) {
  const entry = realpathSync(fileURLToPath(import.meta.url));
  const shared = realpathSync(resolve(dirname(entry), "../../project-models.ts"));
  const { default: register } = await import(pathToFileURL(shared).href);
  return register(pi);
}
