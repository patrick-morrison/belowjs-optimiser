#!/usr/bin/env node

import { program } from 'commander';
import chalk from 'chalk';
import ora from 'ora';
import { glob } from 'glob';
import { existsSync, statSync, readFileSync } from 'fs';
import { basename, dirname, resolve } from 'path';
import { pack } from '../src/pack.js';
import { unpack } from '../src/unpack.js';
import { inspect } from '../src/inspect.js';
import { tileTo3tz, untileFrom3tz } from '../src/tiles3d.js';

const VERSION = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version;

// Format bytes to human readable
function formatBytes(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// Format number with commas
function formatNumber(num) {
  return num.toLocaleString();
}

program
  .name('belowjs-optimiser')
  .description('Optimise GLB photogrammetry models for WebXR on Meta Quest')
  .version(VERSION)
  .showHelpAfterError('\nRun with --help for usage and examples.')
  .addHelpText('after', `
Input notes:
  - Primary command: belowjs-optimiser
  - Compatibility alias: below-optimiser
  - pack accepts .glb files, shell globs, or unpacked *_edit directories.
  - unpack writes an editable directory (default: <name>_edit).
  - info inspects a .glb file and prints model stats.

Requirements:
  - KTX-Software must be installed and "ktx" available on PATH for "pack".
    Install: https://github.com/KhronosGroup/KTX-Software/releases

Common examples:
  belowjs-optimiser pack model.glb
  belowjs-optimiser pack model.glb --scale 0.01
  belowjs-optimiser pack "models/*.glb" --polygon 800000 --suffix "_ar"
  belowjs-optimiser unpack model.glb
  belowjs-optimiser pack model_edit/
  belowjs-optimiser info model.glb

Docs: https://belowjs.com/guides/optimisation.html
`);

const packCommand = program
  .command('pack')
  .description('Optimise GLB files or unpacked directories')
  .argument('<input...>', '.glb file(s), glob(s), or *_edit directory path(s)')
  .option('--no-simplify', 'Skip automatic polygon reduction')
  .option('--polygon <count>', 'Target polygon count for simplification', '1200000')
  .option('--scale <factor>', 'Uniform scene scale factor (for example: 0.01)', '1')
  .option('--suffix <suffix>', 'Output suffix for generated GLB', '-belowjs')
  .action(async (inputs, options) => {
    console.log(chalk.bold(`\nbelowjs-optimiser v${VERSION}\n`));

    // Expand globs and validate inputs
    const files = [];
    for (const input of inputs) {
      const matches = await glob(input, { nodir: false });
      if (matches.length === 0) {
        console.log(chalk.yellow(`Warning: No matches for "${input}"`));
        continue;
      }
      files.push(...matches);
    }

    if (files.length === 0) {
      console.log(chalk.red('Error: No input files found'));
      process.exit(1);
    }

    const targetPolygons = parseInt(options.polygon, 10);
    const scaleFactor = parseFloat(options.scale);
    const suffix = options.suffix;
    const shouldSimplify = options.simplify;

    if (!Number.isFinite(scaleFactor) || scaleFactor <= 0) {
      console.log(chalk.red(`Error: --scale must be a positive number (received: ${options.scale})`));
      process.exit(1);
    }

    for (const input of files) {
      const inputPath = resolve(input);

      if (!existsSync(inputPath)) {
        console.log(chalk.yellow(`Skipping: ${input} (not found)`));
        continue;
      }

      const isDir = statSync(inputPath).isDirectory();
      const baseName = isDir
        ? basename(inputPath).replace(/_edit\d*$/, '')
        : basename(inputPath, '.glb');
      const outputPath = resolve(dirname(inputPath), `${baseName}${suffix}.glb`);

      console.log(chalk.cyan(`\n${isDir ? 'Directory' : 'File'}: ${input}`));
      console.log(chalk.dim('─'.repeat(50)));

      const spinner = ora({ spinner: 'dots' });

      try {
        // Get initial stats
        spinner.start('Analysing model...');
        const stats = await inspect(inputPath);
        spinner.succeed(`Polygons: ${formatNumber(stats.polygons)}, Materials: ${stats.materials}`);

        // Run pack with progress callbacks
        const result = await pack(inputPath, {
          output: outputPath,
          simplify: shouldSimplify,
          targetPolygons,
          scale: scaleFactor,
          onProgress: (step, detail) => {
            spinner.start(detail || step);
          },
          onStep: (step, success, detail) => {
            if (success) {
              spinner.succeed(detail || step);
            } else {
              spinner.fail(detail || step);
            }
          }
        });

        // Final summary
        const reduction = ((1 - result.outputSize / result.inputSize) * 100).toFixed(1);
        console.log(chalk.dim('─'.repeat(50)));
        console.log(
          chalk.green('✓'),
          chalk.bold(basename(outputPath)),
          chalk.dim(`(${formatBytes(result.outputSize)}, ${reduction}% smaller)`)
        );

        if (result.polygonsBefore !== result.polygonsAfter) {
          console.log(
            chalk.dim('  Polygons:'),
            `${formatNumber(result.polygonsBefore)} → ${formatNumber(result.polygonsAfter)}`
          );
        }

      } catch (err) {
        spinner.fail(err.message);
        console.log(chalk.red(`Failed: ${input}`));
        if (process.env.DEBUG) {
          console.error(err);
        }
      }
    }

    console.log('');
  });

packCommand.addHelpText('after', `
Behavior:
  - For .glb input, output is written beside the source file.
  - For directory input, directory must contain <base>.gltf (for example: ship_edit/ship.gltf).
  - Output name is <basename><suffix>.glb (for example: model-belowjs.glb).
  - Use --scale for uniform scene scaling (default: 1, unchanged).
  - Simplification runs only when polygons exceed --polygon, unless --no-simplify is used.
  - Original input files are not modified.

Examples:
  belowjs-optimiser pack model.glb
  belowjs-optimiser pack model.glb --scale 0.01
  belowjs-optimiser pack "models/*.glb" --polygon 800000
  belowjs-optimiser pack model_edit/ --suffix "_ar"
`);

const unpackCommand = program
  .command('unpack')
  .description('Extract editable GLTF + textures from a GLB')
  .argument('<input>', 'GLB file to unpack')
  .argument('[output]', 'Output directory (default: <name>_edit)')
  .action(async (input, output) => {
    console.log(chalk.bold(`\nbelowjs-optimiser v${VERSION}\n`));

    const inputPath = resolve(input);

    if (!existsSync(inputPath)) {
      console.log(chalk.red(`Error: File not found: ${input}`));
      process.exit(1);
    }

    const baseName = basename(inputPath, '.glb');
    const outputDir = output || resolve(dirname(inputPath), `${baseName}_edit`);

    const spinner = ora({ spinner: 'dots' });

    try {
      spinner.start('Extracting textures...');
      const result = await unpack(inputPath, outputDir);
      spinner.succeed(`Extracted to: ${result.outputDir}`);
      console.log(chalk.dim(`  ${result.textureCount} texture(s) extracted`));
    } catch (err) {
      spinner.fail(err.message);
      process.exit(1);
    }

    console.log('');
  });

unpackCommand.addHelpText('after', `
Behavior:
  - Creates an editable folder with .gltf and external texture files.
  - If output directory exists, a unique directory name is used.
  - Use "pack" on that directory after texture edits.

Examples:
  belowjs-optimiser unpack model.glb
  belowjs-optimiser unpack model.glb model_edit_custom
`);

const infoCommand = program
  .command('info')
  .description('Show polygon/material/texture/file-size stats for a GLB')
  .argument('<input>', 'GLB file to inspect')
  .action(async (input) => {
    const inputPath = resolve(input);

    if (!existsSync(inputPath)) {
      console.log(chalk.red(`Error: File not found: ${input}`));
      process.exit(1);
    }

    try {
      const stats = await inspect(inputPath);
      console.log(chalk.bold(`\n${basename(input)}\n`));
      console.log(`  Polygons:  ${formatNumber(stats.polygons)}`);
      console.log(`  Materials: ${stats.materials}`);
      console.log(`  Textures:  ${stats.textures}`);
      console.log(`  Size:      ${formatBytes(stats.fileSize)}`);
      console.log('');
    } catch (err) {
      console.log(chalk.red(`Error: ${err.message}`));
      process.exit(1);
    }
  });

infoCommand.addHelpText('after', `
Example:
  belowjs-optimiser info model.glb
`);

const tileCommand = program
  .command('tile')
  .description('Tile a GLB into a 3D Tiles 1.1 .3tz archive (parallel HLOD + KTX2 + Draco)')
  .argument('<input>', '.glb file to tile')
  .option('-o, --output <path>', 'Output .3tz path (default: <name>.3tz)')
  .option('--preset <name>', 'Draco preset: balanced (16/12/14), compact (14/10/14), exact (20-bit), sequential', 'balanced')
  .option('--leaf-tris <count>', 'Target max triangles per leaf tile', '200000')
  .option('--branch <factor>', 'BVH branching factor (2..8)', '4')
  .option('--textures <mode>', 'Texture storage: external (shared KTX2) or embedded', 'external')
  .option('--no-ktx2', 'Do not encode non-KTX2 textures with BelowKTX')
  .option('--quality <q>', 'BelowKTX quality (1..255)', '64')
  .option('--workers <n>', 'Worker thread count (default: auto)')
  .action(async (input, options) => {
    console.log(chalk.bold(`\nbelowjs-optimiser v${VERSION}\n`));
    const inputPath = resolve(input);
    if (!existsSync(inputPath)) {
      console.log(chalk.red(`Error: File not found: ${input}`));
      process.exit(1);
    }
    const baseName = basename(inputPath, '.glb');
    const outputPath = options.output ? resolve(options.output) : resolve(dirname(inputPath), `${baseName}.3tz`);
    const spinner = ora({ spinner: 'dots' });
    try {
      spinner.start('Tiling model...');
      const res = await tileTo3tz(inputPath, {
        output: outputPath,
        preset: options.preset,
        maxLeafTriangles: parseInt(options.leafTris, 10),
        branchFactor: parseInt(options.branch, 10),
        textureMode: options.textures,
        encodeKtx2: options.ktx2,
        ktx2Quality: parseInt(options.quality, 10),
        ...(options.workers ? { concurrency: parseInt(options.workers, 10) } : {}),
        onProgress: (_phase, detail) => { spinner.text = detail; },
      });
      spinner.succeed(`${basename(outputPath)} (${formatBytes(res.outputSize)}, ${res.tileCount} tiles, depth ${res.maxDepth}) in ${(res.timings.totalMs / 1000).toFixed(2)}s`);
      console.log(chalk.dim(`  Tris: ${formatNumber(res.initialTriangles)} | KTX2: ${res.ktx2Encoded} encoded, ${res.ktx2Passthrough} reused | Textures: ${formatBytes(res.textureBytes)} | Tiles: ${formatBytes(res.tileBytes)}`));
      console.log(chalk.dim(`  Timings: read=${res.timings.readMs}ms ktx2=${res.timings.ktx2Ms}ms build=${res.timings.buildMs}ms write=${res.timings.writeMs}ms`));
    } catch (err) {
      spinner.fail(err.message);
      if (process.env.DEBUG) console.error(err);
      process.exit(1);
    }
    console.log('');
  });

tileCommand.addHelpText('after', `
Examples:
  belowjs-optimiser tile model.glb
  belowjs-optimiser tile CUR01_UE_20million.glb --preset compact -o cur01.3tz
`);

const untileCommand = program
  .command('untile')
  .description('Merge a 3D Tiles 1.1 .3tz archive or tileset.json folder back into a single GLB')
  .argument('<input>', '.3tz archive, tileset.json, or tileset directory')
  .option('-o, --output <path>', 'Output .glb path (default: <name>-merged.glb)')
  .option('--depth <n>', 'Stop descending at tree depth n (default: leaves)')
  .option('--max-error <n>', 'Stop descending when geometricError <= n')
  .option('--weld', 'Weld identical vertices across tile seams')
  .option('--weld-tolerance <meters>', 'Quantized spatial-hash seam weld tolerance in meters (preserves UV/normal splits)')
  .option('--polygon <count>', 'Simplify merged mesh to target polygon count')
  .option('--draco', 'Compress output GLB with Draco')
  .option('--preset <name>', 'Draco preset when --draco is set: exact, balanced, compact, sequential', 'exact')
  .option('--workers <n>', 'Worker thread count (default: auto)')
  .action(async (input, options) => {
    console.log(chalk.bold(`\nbelowjs-optimiser v${VERSION}\n`));
    const inputPath = resolve(input);
    if (!existsSync(inputPath)) {
      console.log(chalk.red(`Error: File not found: ${input}`));
      process.exit(1);
    }
    const weldTolerance = options.weldTolerance !== undefined ? parseFloat(options.weldTolerance) : 0;
    if (options.weldTolerance !== undefined && (!Number.isFinite(weldTolerance) || weldTolerance < 0)) {
      console.log(chalk.red(`Error: --weld-tolerance must be a non-negative number (received: ${options.weldTolerance})`));
      process.exit(1);
    }
    const baseName = statSync(inputPath).isDirectory()
      ? basename(inputPath)
      : basename(inputPath).replace(/\.(3tz|json)$/i, '');
    const outputPath = options.output ? resolve(options.output) : resolve(dirname(inputPath), `${baseName}-merged.glb`);
    const spinner = ora({ spinner: 'dots' });
    try {
      spinner.start('Reading tileset...');
      const res = await untileFrom3tz(inputPath, {
        output: outputPath,
        maxDepth: options.depth !== undefined ? parseInt(options.depth, 10) : Infinity,
        maxError: options.maxError !== undefined ? parseFloat(options.maxError) : null,
        weld: !!options.weld,
        weldTolerance,
        targetPolygons: options.polygon !== undefined ? parseInt(options.polygon, 10) : null,
        useDraco: !!options.draco,
        dracoPreset: options.preset,
        ...(options.workers ? { concurrency: parseInt(options.workers, 10) } : {}),
        onProgress: (_phase, detail) => { spinner.text = detail; },
      });
      spinner.succeed(`${basename(outputPath)} (${formatBytes(res.outputSize)}, ${formatNumber(res.polygonsAfter)} tris, ${res.tileCount} tiles, ${res.textureCount} tex) in ${(res.timings.totalMs / 1000).toFixed(2)}s`);
      const weldInfo = res.weldedVertices || res.snappedSeamVertices
        ? ` | welded=${formatNumber(res.weldedVertices)} snapped=${formatNumber(res.snappedSeamVertices)}`
        : '';
      console.log(chalk.dim(`  Timings: decode=${res.timings.decodeMs}ms merge=${res.timings.mergeMs}ms weld=${res.timings.weldMs}ms simp=${res.timings.simplifyMs}ms write=${res.timings.writeMs}ms${weldInfo}`));
    } catch (err) {
      spinner.fail(err.message);
      if (process.env.DEBUG) console.error(err);
      process.exit(1);
    }
    console.log('');
  });

untileCommand.addHelpText('after', `
Examples:
  belowjs-optimiser untile model.3tz
  belowjs-optimiser untile cur01.3tz --depth 2 -o cur01-preview.glb
  belowjs-optimiser untile cur01.3tz --polygon 1200000 --draco -o cur01-1.2m.glb
`);

program.parse();
