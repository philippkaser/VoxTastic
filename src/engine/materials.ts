// Material table shared between CPU and GPU. Ids are injected into every WGSL module as constants.

export enum Kind {
  Air = 0,
  Static = 1, // never moves (stone, ice, crystal...)
  Semi = 2, // falls straight down when unsupported (dirt, grass, snow)
  Granular = 3, // falls and slides diagonally (sand, gravel, ash)
  Liquid = 4, // water, lava
  Gas = 5, // fire, smoke, steam (rise)
  Struct = 6, // trees: needs a support path to the ground or it breaks loose
  Plant = 7, // small decorative plants, passable, destroyed by flows
}

export enum RClass {
  Pass = 0,
  Opaque = 1,
  Water = 2, // refractive liquid surface, absorbing medium
  Glass = 3, // refractive clear solid
  Volume = 4, // participating media (smoke, steam, fire)
}

export interface MaterialDef {
  name: string;
  kind: Kind;
  rclass: RClass;
  color: string; // sRGB hex albedo
  colorVar?: number; // per-voxel brightness variation
  emit?: string; // emissive color
  emitStrength?: number;
  rough?: number; // 0 = mirror, 1 = matte
  density?: number;
  flam?: number; // ignition chance multiplier
  burnInto?: string; // material produced when ignited
  debris?: string; // material deposited when flying debris lands
  move?: number; // move probability per sim step (viscosity)
  absorb?: number; // extinction coefficient for volumes/water
  playerSolid?: boolean; // collides with the player
  hardness?: number; // resistance to explosions (0..1)
}

const M: [string, MaterialDef][] = [
  ['AIR', { name: 'Air', kind: Kind.Air, rclass: RClass.Pass, color: '#000000', density: 0, playerSolid: false }],
  ['BEDROCK', { name: 'Bedrock', kind: Kind.Static, rclass: RClass.Opaque, color: '#2b2a30', colorVar: 0.3, hardness: 1 }],
  ['STONE', { name: 'Stone', kind: Kind.Static, rclass: RClass.Opaque, color: '#8a8a90', colorVar: 0.18, debris: 'GRAVEL', hardness: 0.55, rough: 0.9 }],
  ['DIRT', { name: 'Dirt', kind: Kind.Semi, rclass: RClass.Opaque, color: '#77512f', colorVar: 0.22, density: 2.0, debris: 'DIRT', hardness: 0.15 }],
  ['GRASS', { name: 'Grass', kind: Kind.Semi, rclass: RClass.Opaque, color: '#5f9e35', colorVar: 0.22, density: 2.0, flam: 0.05, burnInto: 'DIRT', debris: 'DIRT', hardness: 0.15 }],
  ['SAND', { name: 'Sand', kind: Kind.Granular, rclass: RClass.Opaque, color: '#e3cf91', colorVar: 0.14, density: 1.6, debris: 'SAND', hardness: 0.1 }],
  ['GRAVEL', { name: 'Gravel', kind: Kind.Granular, rclass: RClass.Opaque, color: '#7f7b76', colorVar: 0.35, density: 1.9, debris: 'GRAVEL', hardness: 0.2 }],
  ['WATER', { name: 'Water', kind: Kind.Liquid, rclass: RClass.Water, color: '#1f5f8f', density: 1.0, move: 1.0, absorb: 0.08, rough: 0.05, playerSolid: false, debris: 'WATER' }],
  ['LAVA', { name: 'Lava', kind: Kind.Liquid, rclass: RClass.Opaque, color: '#ff6a1a', emit: '#ff5a12', emitStrength: 4.5, density: 2.6, move: 0.22, playerSolid: false, debris: 'LAVA' }],
  ['WOOD', { name: 'Oak Wood', kind: Kind.Struct, rclass: RClass.Opaque, color: '#6e4b2d', colorVar: 0.25, flam: 0.016, burnInto: 'BURNING_WOOD', debris: 'LOOSE_WOOD', hardness: 0.3 }],
  ['LEAVES', { name: 'Leaves', kind: Kind.Struct, rclass: RClass.Opaque, color: '#3f8a2c', colorVar: 0.35, flam: 0.045, burnInto: 'BURNING_LEAVES', debris: 'LEAF_LITTER', hardness: 0.02 }],
  ['LOOSE_WOOD', { name: 'Splintered Wood', kind: Kind.Granular, rclass: RClass.Opaque, color: '#7f5a37', colorVar: 0.3, density: 0.6, flam: 0.05, burnInto: 'EMBER', debris: 'LOOSE_WOOD', hardness: 0.1 }],
  ['LEAF_LITTER', { name: 'Leaf Litter', kind: Kind.Granular, rclass: RClass.Opaque, color: '#6f7a2c', colorVar: 0.4, density: 0.3, flam: 0.4, burnInto: 'FIRE', move: 0.6, debris: 'LEAF_LITTER', hardness: 0.02 }],
  ['FIRE', { name: 'Fire', kind: Kind.Gas, rclass: RClass.Volume, color: '#ff8a2a', emit: '#ff7a1e', emitStrength: 7, density: -0.5, move: 0.55, absorb: 0.35, playerSolid: false }],
  ['SMOKE', { name: 'Smoke', kind: Kind.Gas, rclass: RClass.Volume, color: '#3b3836', density: -0.3, move: 0.45, absorb: 0.55, playerSolid: false }],
  ['STEAM', { name: 'Steam', kind: Kind.Gas, rclass: RClass.Volume, color: '#e6ecf0', density: -0.6, move: 0.8, absorb: 0.4, playerSolid: false }],
  ['ASH', { name: 'Ash', kind: Kind.Granular, rclass: RClass.Opaque, color: '#5b5957', colorVar: 0.25, density: 0.8, move: 0.7, debris: 'ASH', hardness: 0.02 }],
  ['ICE', { name: 'Ice', kind: Kind.Static, rclass: RClass.Glass, color: '#b4dcf2', colorVar: 0.06, rough: 0.08, absorb: 0.25, debris: 'SNOW', hardness: 0.25 }],
  ['SNOW', { name: 'Snow', kind: Kind.Semi, rclass: RClass.Opaque, color: '#f2f6fa', colorVar: 0.06, density: 1.2, debris: 'SNOW', hardness: 0.05 }],
  ['OBSIDIAN', { name: 'Obsidian', kind: Kind.Static, rclass: RClass.Opaque, color: '#1c1624', colorVar: 0.2, rough: 0.15, debris: 'GRAVEL', hardness: 0.8 }],
  ['CRYSTAL', { name: 'Arcane Crystal', kind: Kind.Static, rclass: RClass.Opaque, color: '#b77cff', colorVar: 0.15, emit: '#a45cff', emitStrength: 2.6, rough: 0.1, debris: 'CRYSTAL_SHARD', hardness: 0.4 }],
  ['EMBER', { name: 'Embers', kind: Kind.Granular, rclass: RClass.Opaque, color: '#3a2016', colorVar: 0.3, emit: '#ff4a10', emitStrength: 3, density: 1.3, flam: 0, debris: 'EMBER', hardness: 0.05 }],
  ['CHARCOAL', { name: 'Charcoal', kind: Kind.Struct, rclass: RClass.Opaque, color: '#1f1b19', colorVar: 0.25, emit: '#ff4010', emitStrength: 2.5, debris: 'ASH', hardness: 0.1 }],
  ['BURNING_WOOD', { name: 'Burning Wood', kind: Kind.Struct, rclass: RClass.Opaque, color: '#3a2214', colorVar: 0.3, emit: '#ff6a18', emitStrength: 5, debris: 'EMBER', hardness: 0.2 }],
  ['TALLGRASS', { name: 'Tall Grass', kind: Kind.Plant, rclass: RClass.Opaque, color: '#6cb03e', colorVar: 0.3, flam: 0.5, burnInto: 'FIRE', playerSolid: false, debris: 'LEAF_LITTER', hardness: 0 }],
  ['FLOWER', { name: 'Wildflower', kind: Kind.Plant, rclass: RClass.Opaque, color: '#e84a5f', colorVar: 0.1, flam: 0.4, burnInto: 'FIRE', playerSolid: false, debris: 'LEAF_LITTER', hardness: 0 }],
  ['MUSHROOM', { name: 'Glowcap', kind: Kind.Plant, rclass: RClass.Opaque, color: '#58e0d0', colorVar: 0.15, emit: '#3fe8ff', emitStrength: 2.2, flam: 0.15, burnInto: 'FIRE', playerSolid: false, debris: 'LEAF_LITTER', hardness: 0 }],
  ['BRICK', { name: 'Ancient Brick', kind: Kind.Static, rclass: RClass.Opaque, color: '#9a8f7c', colorVar: 0.2, debris: 'GRAVEL', hardness: 0.6 }],
  ['RUNE', { name: 'Runestone', kind: Kind.Static, rclass: RClass.Opaque, color: '#3a4a6a', colorVar: 0.1, emit: '#4aa8ff', emitStrength: 3.5, debris: 'GRAVEL', hardness: 0.7 }],
  ['GLASS', { name: 'Glass', kind: Kind.Static, rclass: RClass.Glass, color: '#d8f0e8', colorVar: 0.03, rough: 0.02, absorb: 0.05, debris: 'SAND', hardness: 0.1 }],
  ['BASALT', { name: 'Basalt', kind: Kind.Static, rclass: RClass.Opaque, color: '#45403f', colorVar: 0.2, debris: 'GRAVEL', hardness: 0.6 }],
  ['MOSS', { name: 'Mossy Stone', kind: Kind.Static, rclass: RClass.Opaque, color: '#5d7a3e', colorVar: 0.25, debris: 'GRAVEL', hardness: 0.5 }],
  ['MAGIC_LEAVES', { name: 'Spirit Leaves', kind: Kind.Struct, rclass: RClass.Opaque, color: '#d39bff', colorVar: 0.3, emit: '#b56bff', emitStrength: 0.9, flam: 0.02, burnInto: 'BURNING_LEAVES', debris: 'LEAF_LITTER', hardness: 0.02 }],
  ['BIRCH', { name: 'Birch Wood', kind: Kind.Struct, rclass: RClass.Opaque, color: '#dcd8cc', colorVar: 0.25, flam: 0.02, burnInto: 'BURNING_WOOD', debris: 'LOOSE_WOOD', hardness: 0.3 }],
  ['PINE_LEAVES', { name: 'Pine Needles', kind: Kind.Struct, rclass: RClass.Opaque, color: '#2b5a33', colorVar: 0.3, flam: 0.05, burnInto: 'BURNING_LEAVES', debris: 'LEAF_LITTER', hardness: 0.02 }],
  ['MAGIC_GRASS', { name: 'Arcane Moss', kind: Kind.Semi, rclass: RClass.Opaque, color: '#7a5fc8', colorVar: 0.25, density: 2.0, flam: 0.04, burnInto: 'DIRT', debris: 'DIRT', hardness: 0.15 }],
  ['CRYSTAL_SHARD', { name: 'Crystal Shards', kind: Kind.Granular, rclass: RClass.Opaque, color: '#b07cff', colorVar: 0.2, emit: '#9a50ff', emitStrength: 1.6, density: 1.7, debris: 'CRYSTAL_SHARD', hardness: 0.1 }],
  ['SPIRIT_WOOD', { name: 'Spirit Wood', kind: Kind.Struct, rclass: RClass.Opaque, color: '#4b3a66', colorVar: 0.25, flam: 0.01, burnInto: 'BURNING_WOOD', debris: 'LOOSE_WOOD', hardness: 0.3 }],
  ['PALM_LEAVES', { name: 'Palm Fronds', kind: Kind.Struct, rclass: RClass.Opaque, color: '#58a33a', colorVar: 0.3, flam: 0.05, burnInto: 'BURNING_LEAVES', debris: 'LEAF_LITTER', hardness: 0.02 }],
  // leaves smoulder in place for a few seconds instead of flashing straight into flame
  ['BURNING_LEAVES', { name: 'Smouldering Leaves', kind: Kind.Struct, rclass: RClass.Opaque, color: '#4a2a12', colorVar: 0.4, emit: '#ff5a14', emitStrength: 3.2, debris: 'ASH', hardness: 0.02 }],
  ['GOLD', { name: 'Gold Ore', kind: Kind.Static, rclass: RClass.Opaque, color: '#ffc94a', colorVar: 0.2, rough: 0.25, debris: 'GRAVEL', hardness: 0.6 }],
];

export const MATERIALS: MaterialDef[] = M.map(([, d]) => d);
export const MAT: Record<string, number> = Object.fromEntries(M.map(([k], i) => [k, i]));
export const MAT_KEYS: string[] = M.map(([k]) => k);
export const MAT_COUNT = M.length;
export const MAT_SLOTS = 64;

function srgbToLinear(c: number) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
export function hexToLinear(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [srgbToLinear(((n >> 16) & 255) / 255), srgbToLinear(((n >> 8) & 255) / 255), srgbToLinear((n & 255) / 255)];
}

/** Packs the table into the GPU uniform layout (64 bytes per material). */
export function buildMaterialBuffer(): ArrayBuffer {
  const buf = new ArrayBuffer(MAT_SLOTS * 64);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  MATERIALS.forEach((m, i) => {
    const o = i * 16;
    const c = hexToLinear(m.color);
    f[o + 0] = c[0];
    f[o + 1] = c[1];
    f[o + 2] = c[2];
    f[o + 3] = m.colorVar ?? 0.1;
    const e = m.emit ? hexToLinear(m.emit) : [0, 0, 0];
    const s = m.emitStrength ?? 0;
    f[o + 4] = e[0] * s;
    f[o + 5] = e[1] * s;
    f[o + 6] = e[2] * s;
    f[o + 7] = m.rough ?? 0.85;
    f[o + 8] = m.density ?? 99;
    f[o + 9] = m.flam ?? 0;
    f[o + 10] = m.absorb ?? 0;
    f[o + 11] = m.move ?? 1;
    u[o + 12] = m.kind;
    u[o + 13] = m.rclass;
    u[o + 14] = m.burnInto ? MAT[m.burnInto] : i;
    u[o + 15] = (m.debris ? MAT[m.debris] : i) | ((m.playerSolid === false ? 0 : 1) << 8) | (Math.round((m.hardness ?? 0.3) * 255) << 16);
  });
  return buf;
}

export function materialName(id: number): string {
  return MATERIALS[id]?.name ?? 'Unknown';
}
