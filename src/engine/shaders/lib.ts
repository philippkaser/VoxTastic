// Assembles WGSL modules from shared snippets + generated constants.
import commonSrc from './common.wgsl?raw';
import matfnsSrc from './matfns.wgsl?raw';
import noiseSrc from './noise.wgsl?raw';
import traceSrc from './trace.wgsl?raw';
import skySrc from './sky.wgsl?raw';
import renderSrc from './render.wgsl?raw';
import postSrc from './post.wgsl?raw';
import worldgenSrc from './worldgen.wgsl?raw';
import treesSrc from './trees.wgsl?raw';
import simcoreSrc from './simcore.wgsl?raw';
import simSrc from './sim.wgsl?raw';
import particlesSrc from './particles.wgsl?raw';
import editsSrc from './edits.wgsl?raw';
import projSrc from './projectiles.wgsl?raw';
import giSrc from './gicache.wgsl?raw';
import bodiesSrc from './bodies.wgsl?raw';
import denoiseSrc from './denoise.wgsl?raw';
import { MAT_KEYS, Kind, RClass } from '../materials';
import { giShift } from '../config';

export interface ShaderConfig {
  wx: number;
  wy: number;
  wz: number;
  seed: number;
  seaLevel: number;
  cacheSize: number;
  vs: number;
}

export function header(c: ShaderConfig): string {
  const lines: string[] = [];
  lines.push(`const WX: i32 = ${c.wx};`, `const WY: i32 = ${c.wy};`, `const WZ: i32 = ${c.wz};`);
  lines.push(`const BX: i32 = ${c.wx / 8};`, `const BY: i32 = ${c.wy / 8};`, `const BZ: i32 = ${c.wz / 8};`);
  // 32^3 chunks (4^3 bricks): coarsest level of the tracer's hierarchy
  lines.push(`const CX: i32 = ${c.wx / 32};`, `const CY: i32 = ${c.wy / 32};`, `const CZ: i32 = ${c.wz / 32};`);
  const nb = (c.wx / 8) * (c.wy / 8) * (c.wz / 8);
  // the "bricks" buffer packs: brick info [nb] | 512-bit occupancy masks [nb * 16] | chunk counts
  lines.push(`const MASK_OFF: u32 = ${nb}u;`, `const CHUNK_OFF: u32 = ${nb * 17}u;`);
  // voxels per 25 cm unit; GI cache groups 2^GI_SHIFT voxels per axis
  lines.push(`const VS: f32 = ${c.vs.toFixed(4)};`, `const GI_SHIFT: u32 = ${giShift(c.vs)}u;`);
  lines.push(`const SEED: u32 = ${c.seed >>> 0}u;`, `const SEA_LEVEL: i32 = ${c.seaLevel};`);
  lines.push(`const CACHE_SIZE: u32 = ${c.cacheSize}u;`, `const CACHE_MASK: u32 = ${c.cacheSize - 1}u;`);
  lines.push(`const SKY_SCALE: f32 = 12.0;`);
  MAT_KEYS.forEach((k, i) => lines.push(`const MAT_${k}: u32 = ${i}u;`));
  for (const [k, v] of Object.entries(Kind)) if (typeof v === 'number') lines.push(`const K_${k.toUpperCase()}: u32 = ${v}u;`);
  for (const [k, v] of Object.entries(RClass)) if (typeof v === 'number') lines.push(`const RC_${k.toUpperCase()}: u32 = ${v}u;`);
  return lines.join('\n') + '\n';
}

/** Splits a multi-entry file on `//#entry name` markers. */
export function sections(src: string): Record<string, string> {
  const out: Record<string, string> = {};
  const parts = src.split(/^\/\/#entry\s+/m);
  for (let i = 1; i < parts.length; i++) {
    const nl = parts[i].indexOf('\n');
    const name = parts[i].slice(0, nl).trim();
    out[name] = parts[i].slice(nl + 1);
  }
  return out;
}

const post = sections(postSrc);
const sim = sections(simSrc);
const parts = sections(particlesSrc);
const edits = sections(editsSrc);
const proj = sections(projSrc);
const gi = sections(giSrc);
const bodies = sections(bodiesSrc);
const dn = sections(denoiseSrc);

export function buildShaders(c: ShaderConfig) {
  const h = header(c);
  const simBase = [h, commonSrc, matfnsSrc, traceSrc, simcoreSrc].join('\n');
  return {
    render: [h, commonSrc, matfnsSrc, skySrc, traceSrc, renderSrc].join('\n'),
    taa: [h, commonSrc, post.taa].join('\n'),
    bloomDown: [h, commonSrc, post.bloomDown].join('\n'),
    bloomUp: [h, commonSrc, post.bloomUp].join('\n'),
    exposure: [h, commonSrc, post.exposure].join('\n'),
    composite: [h, commonSrc, post.composite].join('\n'),
    skygen: [h, commonSrc, skySrc, post.skygen].join('\n'),
    resolve: [h, commonSrc, gi.resolve].join('\n'),
    giTemporal: [h, commonSrc, dn.giCommon, dn.giTemporal].join('\n'),
    giAtrous: [h, commonSrc, dn.giCommon, dn.giAtrous].join('\n'),
    clearCache: [h, commonSrc, gi.clearCache].join('\n'),
    worldgen: [h, commonSrc, matfnsSrc, noiseSrc, worldgenSrc, treesSrc].join('\n'),
    compactClear: simBase + sim.compactClear,
    compact: simBase + sim.compact,
    compactFinal: simBase + sim.compactFinal,
    step: simBase + sim.step,
    support: simBase + sim.support,
    recount: simBase + sim.summary + sim.recount,
    brickInit: simBase + sim.summary + sim.brickInit,
    occupancy: simBase + sim.occupancy,
    particleUpdate: simBase + parts.particleUpdate,
    stream: simBase + parts.stream,
    applyEdits: [simBase, noiseSrc, treesSrc, edits.applyEdits].join('\n'),
    projectiles: simBase + proj.projectiles,
    bodyClaim: simBase + bodies.bodyCommon + bodies.bodyClaim,
    bodyUnstamp: simBase + bodies.bodyCommon + bodies.bodyUnstamp,
    bodyStamp: simBase + bodies.bodyCommon + bodies.bodyStamp,
    bodyFreeze: simBase + bodies.bodyCommon + bodies.bodyFreeze,
    regionMask: simBase + bodies.bodyCommon + bodies.regionMask,
  };
}
export type ShaderSet = ReturnType<typeof buildShaders>;
