import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ModelRuntime } from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';
import { requireThinkingLevel } from './model_thinking.mjs';
import projectModels from '../../../configs/pi/project-models.ts';
const [provider, id, requested] = process.argv.slice(2);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'nav-thinking-'));
try {
  const runtime = await ModelRuntime.create({authPath:path.join(temp,'auth.json'),modelsPath:null,
    modelsStorePath:path.join(temp,'models'),refreshOnCreate:false});
  projectModels({registerProvider:(name, config) => runtime.registerProvider(name,config)});
  const model = runtime.getModel(provider,id);
  if (!model) throw new Error(`Model is not registered: ${provider}/${id}`);
  const supported = requireThinkingLevel(model, requested);
  console.log(JSON.stringify({provider,id,thinking_level:requested,supported}));
} finally { fs.rmSync(temp,{recursive:true,force:true}); }
