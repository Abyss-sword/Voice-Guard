// Validate this project's configuration against the actual course frontend schema.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';

const repo = path.resolve(process.argv[2] || fileURLToPath(new URL('../../algorithm_research_frontend/', import.meta.url)));
const output = path.resolve(process.argv[3] || 'outputs/course/platform-contract.json');
const methodId = process.argv[4] || 'group_a036_voice_guard';
const source = fileURLToPath(new URL('../platform/', import.meta.url));
const {validateManifest,validateParameters,defaultsFor} = await import(pathToFileURL(path.join(repo,'src/lib/contract.js')).href);
const configPath = path.join(repo,'public/methods',methodId+'.json');
const raw = await fs.readFile(configPath);
const method = validateManifest(JSON.parse(raw.toString('utf8')));
assert.equal(method.id, methodId);
const index = JSON.parse(await fs.readFile(path.join(repo,'public/methods/index.json'),'utf8'));
assert.equal(index.filter(file => file === methodId+'.json').length, 1);
const ids = await Promise.all(index.map(async file => validateManifest(JSON.parse(
  await fs.readFile(path.join(repo,'public/methods',file),'utf8')
)).id));
assert.equal(new Set(ids).size, ids.length, 'Method IDs must be unique in the catalog');
const mirrored = [
  [path.join(source,'methods',methodId+'.json'), configPath],
  [path.join(source,'service/adapter.py'), path.join(repo,'algorithms',methodId,'adapter.py')],
];
for (const [canonical, copy] of mirrored) {
  const [a,b] = await Promise.all([canonical,copy].map(file => fs.readFile(file,'utf8')));
  assert.equal(a.replaceAll('\r\n','\n'), b.replaceAll('\r\n','\n'), `Out of sync: ${copy}`);
}
const errors = validateParameters(method,defaultsFor(method));
if (Object.keys(errors).length) throw new Error(JSON.stringify(errors));
const sampleRoot = path.join(repo,'public/samples',methodId);
const provenance = JSON.parse(await fs.readFile(path.join(sampleRoot,'sample-provenance.json'),'utf8'));
const assets=[];
for (const [filename, expected] of Object.entries(provenance.audio_sha256)) {
  assert.equal(path.basename(filename), filename);
  const bytes = await fs.readFile(path.join(sampleRoot,filename));
  assert.deepEqual(bytes,await fs.readFile(path.join(source,'samples',methodId,filename)),filename);
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  assert.equal(sha256,expected,filename);
  assets.push({path:`samples/${methodId}/${filename}`,bytes:bytes.length,sha256});
}
for (const example of method.examples) {
  assert.deepEqual(validateParameters(method, {...defaultsFor(method),...example.parameters}),{});
  if (example.run_inputs) {
    for (const field of ['defend_audio','adv_audio']) {
      assert(assets.some(asset => asset.path === example.run_inputs[field]), field);
    }
  }
  if (example.parameters) assert.deepEqual(example.parameters,provenance.online_parameters[example.title]);
  else assert(provenance.offline.examples.includes(example.title),example.title);
  for (const asset of [example.input,example.output]) assert(assets.some(item => item.path === asset.src), asset.src);
}
assert(assets.reduce((total, file) => total + file.bytes, 0) < 20 * 1024**2, 'Sample assets exceed 20 MiB');
const result={checked_utc:new Date().toISOString(),method_id:method.id,configuration_schema_valid:true,
              default_parameters_valid:true,configuration_sha256:createHash('sha256').update(raw).digest('hex'),
              assets,endpoint:method.adapter.endpoint,live_api_tested:false,
              note:'Schema, defaults and preview files only. Live request and returned artifacts require a separate API test.'};
await fs.mkdir(path.dirname(output),{recursive:true});
await fs.writeFile(output,JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result,null,2));
