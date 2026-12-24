#!/usr/bin/env node
// Node 20+ preview1 runner. Only run trusted WASI programs.
import assert from 'node:assert/strict';
import { closeSync, mkdtempSync, openSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { WASI } from 'node:wasi';

const usage = 'Usage: run_wasi_parity.mjs <file.wasm> [--expect-wide4 Scalar4|Wasm128] | --self-test';
// Keep the frozen digest in the shared Rust pipeline alone.
const source = readFileSync(new URL('../crates/prepose-bench/src/parity.rs', import.meta.url), 'utf8');
const golden = source.match(/const GOLDEN_PIPELINE_BLAKE3: &str =\s*"([a-f0-9]{64})"/)?.[1];
assert.ok(golden, 'Missing GOLDEN_PIPELINE_BLAKE3');

function parse(args) {
  const { values, positionals } = parseArgs({
    args, allowPositionals: true,
    options: { 'self-test': { type: 'boolean' }, 'expect-wide4': { type: 'string' } },
  });
  const expected = values['expect-wide4'];
  if (values['self-test'] && args.length === 1) return { selfTest: true };
  if (values['self-test'] || positionals.length !== 1 || ![undefined, 'Scalar4', 'Wasm128'].includes(expected)) {
    throw new Error(usage);
  }
  return { file: positionals[0], expected };
}

function run(bytes) {
  const dir = mkdtempSync(join(tmpdir(), 'wasi-parity-'));
  const output = join(dir, 'stdout');
  try {
    const stdout = openSync(output, 'w');
    try {
      const wasi = new WASI({ version: 'preview1', args: ['wasi_parity'], env: {}, stdout, returnOnExit: true });
      const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {
        wasi_snapshot_preview1: wasi.wasiImport,
      });
      assert.equal(wasi.start(instance), 0, 'WASI parity execution failed');
    } finally {
      closeSync(stdout);
    }
    return readFileSync(output, 'utf8').trim();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function verify(line, expected) {
  const match = /^arch=wasm32 scalar4=Scalar4 wide4=(Scalar4|Wasm128) auto=\1 blake3=([a-f0-9]{64})$/.exec(line);
  assert.ok(match, `Unexpected parity report: ${line}`);
  assert.equal(match[2], golden, 'Golden digest mismatch');
  if (expected) assert.equal(match[1], expected, 'Unexpected Wide4 backend');
}

try {
  const options = parse(process.argv.slice(2));
  if (options.selfTest) {
    assert.deepEqual(parse(['a.wasm', '--expect-wide4', 'Wasm128']), { file: 'a.wasm', expected: 'Wasm128' });
    assert.throws(() => parse([]));
    assert.throws(() => parse(['a.wasm', '--expect-wide4', 'Neon']));
    // (module (memory (export "memory") 1) (func (export "_start")))
    const tiny = '0061736d01000000010401600000030201000503010001071302066d656d6f72790200065f737461727400000a040102000b';
    assert.equal(run(Buffer.from(tiny, 'hex')), '');
    const line = `arch=wasm32 scalar4=Scalar4 wide4=Scalar4 auto=Scalar4 blake3=${golden}`;
    verify(line, 'Scalar4');
    assert.throws(() => verify(line, 'Wasm128'));
    assert.throws(() => verify(line.replace(golden, '0'.repeat(64))));
    console.log('WASI parity self-test passed');
  } else {
    const line = run(readFileSync(options.file));
    verify(line, options.expected);
    console.log(line);
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
