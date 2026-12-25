import { createRequire } from 'module';
import { dirname, join } from 'path';
import { existsSync } from 'fs';

const require = createRequire(import.meta.url);

/**
 * Path to the gltf-transform CLI installed as this package's own dependency.
 *
 * Do not use `npx gltf-transform`: npx resolves from the caller's working
 * directory, so when belowjs-optimiser is installed inside another app (for
 * example BelowVR) it can miss this dependency and try to download the CLI
 * from the registry at job time.
 */
export function resolveGltfTransformCli() {
  // The package's `exports` hide package.json, so walk up from its entry.
  const entry = require.resolve('@gltf-transform/cli');
  let dir = dirname(entry);
  while (!existsSync(join(dir, 'package.json'))) {
    const parent = dirname(dir);
    if (parent === dir) throw new Error('Could not locate @gltf-transform/cli');
    dir = parent;
  }
  const { bin } = require(join(dir, 'package.json'));
  const relative = typeof bin === 'string' ? bin : bin?.['gltf-transform'];
  if (!relative) throw new Error('@gltf-transform/cli has no gltf-transform binary');
  return join(dir, relative);
}

/** [command, args] for running gltf-transform with the current Node binary. */
export function gltfTransformCommand(args) {
  return [process.execPath, [resolveGltfTransformCli(), ...args]];
}
