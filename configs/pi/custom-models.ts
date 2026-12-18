import { readFileSync } from "node:fs";
import { isAbsolute } from "node:path";

type LocalModel = { id: string; name: string; port: number; url?: string };
const bases = new Set(["qwen3.6-35b-a3b", "qwen3.5-122b-a10b"]);
const fields = new Set(["id", "name", "baseModel", "baseUrl"]);

function endpoint(value: unknown): string {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error("Custom model requires an explicit baseUrl ending in /v1");
  }
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) || !url.hostname ||
      url.username || url.password || url.search || url.hash ||
      url.pathname.replace(/\/+$/, "") !== "/v1") {
    throw new Error("Custom model baseUrl must be an HTTP(S) /v1 endpoint without credentials, query or fragment");
  }
  return url.href.replace(/\/+$/, "");
}

export function withCustomModels<T extends LocalModel>(models: T[], env = process.env): T[] {
  const inline = env.VLN_CUSTOM_MODELS;
  const file = env.VLN_CUSTOM_MODELS_FILE;
  if (inline && file) throw new Error("Set only one of VLN_CUSTOM_MODELS and VLN_CUSTOM_MODELS_FILE");
  if (file && !isAbsolute(file)) throw new Error("VLN_CUSTOM_MODELS_FILE must be an absolute path");
  const raw: unknown = inline || file ? JSON.parse(inline || readFileSync(file!, "utf8")) : [];
  if (!Array.isArray(raw)) throw new Error("Custom models must be a JSON array");
  const lookup = (id: unknown) => {
    const base = models.find(model => model.id === id);
    if (!base || !bases.has(base.id)) {
      throw new Error("Self-trained model requires a supported Qwen base model");
    }
    return base;
  };
  const result = [...models];
  const ids = new Set(models.map(model => model.id));
  for (const value of raw) {
    if (!value || typeof value !== "object" || Array.isArray(value) ||
        Object.keys(value).some(key => !fields.has(key))) {
      throw new Error("Custom model fields are id, name (optional), baseModel and baseUrl");
    }
    if (typeof value.id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(value.id)) {
      throw new Error("Custom model id must contain only letters, numbers, dot, dash or underscore");
    }
    if (ids.has(value.id)) throw new Error(`Duplicate custom model id: ${value.id}`);
    if (value.name !== undefined && (typeof value.name !== "string" || !value.name.trim())) {
      throw new Error("Custom model name must be a nonempty string");
    }
    const base = lookup(value.baseModel);
    result.push({ ...base, id: value.id, name: value.name ?? value.id, url: endpoint(value.baseUrl) });
    ids.add(value.id);
  }
  if (env.VLN_TEST_MODEL_ID) {
    const base = lookup(env.VLN_TEST_MODEL_BASE);
    const id = env.VLN_TEST_MODEL_ID;
    const configured = raw.find(value => value.id === id);
    if (configured) {
      const legacyUrl = base.url || `http://127.0.0.1:${base.port}/v1`;
      if (configured.baseModel !== base.id || endpoint(configured.baseUrl) !== endpoint(legacyUrl)) {
        throw new Error(`Custom model conflicts with VLN_TEST_MODEL_ID: ${id}`);
      }
    } else {
      if (ids.has(id)) throw new Error(`Duplicate custom model id: ${id}`);
      result.push({ ...base, id, name: id });
    }
  }
  return result;
}
