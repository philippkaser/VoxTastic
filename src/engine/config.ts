export type WorldSize = 'tiny' | 'small' | 'medium' | 'large' | 'huge';
export type Quality = 'low' | 'medium' | 'high' | 'ultra';
/** Voxels per 25 cm. Everything in the game is authored in 25 cm "units" and multiplied by this. */
export type Detail = 1 | 2 | 3 | 4;

/** Physical world footprints, in 25 cm units (the world is 128 units = 32 m tall). */
export const WORLD_SIZES: Record<WorldSize, { units: number; label: string }> = {
  tiny: { units: 192, label: 'Glade · 48 m' },
  small: { units: 256, label: 'Islet · 64 m' },
  medium: { units: 384, label: 'Isle · 96 m' },
  large: { units: 512, label: 'Archipelago · 128 m' },
  huge: { units: 768, label: 'Realm · 192 m' },
};

export const DETAILS: Record<Detail, { label: string; hint: string }> = {
  1: { label: 'Classic · 25 cm voxels', hint: 'Chunky, lightest on the GPU' },
  2: { label: 'Fine · 12.5 cm voxels', hint: '8× the voxels of Classic' },
  3: { label: 'Ultra · 8 cm voxels', hint: '27× the voxels of Classic' },
  4: { label: 'Extreme · 6 cm voxels', hint: '64× the voxels of Classic, for high-end GPUs' },
};

/** The GI cache groups 2^shift voxels per axis, so its cost stays near Classic's as voxels shrink. */
export function giShift(vs: number): number {
  return vs >= 4 ? 2 : vs > 1 ? 1 : 0;
}

export interface WorldShape {
  wx: number;
  wy: number;
  wz: number;
  vs: number;
}

const r32 = (x: number) => Math.max(32, Math.round(x / 32) * 32);

export function worldShape(size: WorldSize, detail: Detail): WorldShape {
  const u = WORLD_SIZES[size].units;
  return { wx: r32(u * detail), wy: r32(128 * detail), wz: r32(u * detail), vs: detail };
}

/** Bytes of the one big voxel buffer (the binding that hits GPU limits first). */
export function voxelBytes(s: WorldShape): number {
  return s.wx * s.wy * s.wz * 4;
}

/** Hard limits of the packed GI cache key (10 bits x/z, 8 bits y, after GI grouping). */
export function shapeSupported(s: WorldShape): boolean {
  const g = 1 << giShift(s.vs);
  return s.wx / g <= 1024 && s.wz / g <= 1024 && s.wy / g <= 256;
}

export interface QualityPreset {
  renderScale: number;
  giStride: number; // 1 = GI ray every pixel, 2 = checkerboard, 4 = quarter
  giDistance: number;
  smoothGI: boolean;
}

export const QUALITY: Record<Quality, QualityPreset> = {
  low: { renderScale: 0.5, giStride: 4, giDistance: 64, smoothGI: false },
  medium: { renderScale: 0.67, giStride: 2, giDistance: 96, smoothGI: true },
  high: { renderScale: 0.85, giStride: 2, giDistance: 128, smoothGI: true },
  ultra: { renderScale: 1.0, giStride: 1, giDistance: 160, smoothGI: true },
};

export interface Settings {
  quality: Quality;
  renderScale: number;
  autoScale: boolean;
  giStride: number;
  giDistance: number;
  smoothGI: boolean;
  fov: number;
  sensitivity: number;
  timeOfDay: number; // 0..24
  timeSpeed: number; // in-game hours per real minute
  cloudCover: number;
  fog: number;
  bloom: number;
  simSteps: number;
  fireSpread: number;
  creative: boolean;
  invertY: boolean;
  volume: number;
  showStats: boolean;
}

export function defaultSettings(q: Quality = 'high'): Settings {
  const p = QUALITY[q];
  return {
    quality: q,
    renderScale: p.renderScale,
    autoScale: true,
    giStride: p.giStride,
    giDistance: p.giDistance,
    smoothGI: p.smoothGI,
    fov: 75,
    sensitivity: 1,
    timeOfDay: 9.5,
    timeSpeed: 0.5,
    cloudCover: 0.45,
    fog: 1,
    bloom: 0.06,
    simSteps: 3,
    fireSpread: 0.16,
    creative: false,
    invertY: false,
    volume: 0.7,
    showStats: false,
  };
}

export interface WorldParams {
  size: WorldSize;
  detail: Detail;
  seed: number;
}
