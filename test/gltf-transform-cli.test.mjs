import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import { readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gltfTransformCommand, resolveGltfTransformCli } from '../src/gltf-transform-cli.js';

const root = new URL('..', import.meta.url).pathname;

test('gltf-transform CLI is a declared runtime dependency', () => {
  const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
  assert.ok(pkg.dependencies?.['@gltf-transform/cli'],
    'pack/unpack spawn gltf-transform, so it must ship with the package');
  assert.match(resolveGltfTransformCli(), /@gltf-transform[\\/]cli[\\/]/);
});

test('source never shells out through npx', () => {
  for (const file of readdirSync(join(root, 'src'))) {
    if (!file.endsWith('.js')) continue;
    const source = readFileSync(join(root, 'src', file), 'utf8');
    assert.doesNotMatch(source, /exec\(\s*['"]npx['"]/, `${file} must not run npx`);
  }
});

test('gltf-transform runs from an unrelated working directory', () => {
  const [command, args] = gltfTransformCommand(['--version']);
  const output = execFileSync(command, args, { cwd: tmpdir(), encoding: 'utf8' });
  assert.match(output, /\d+\.\d+\.\d+/);
});
