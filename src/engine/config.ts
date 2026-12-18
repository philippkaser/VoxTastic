export type WorldSize = 'small' | 'medium' | 'large' | 'huge';
export type Quality = 'low' | 'medium' | 'high' | 'ultra';

export const WORLD_SIZES: Record<WorldSize, { wx: number; wy: number; wz: number; label: string }> = {
  small: { wx: 256, wy: 128, wz: 256, label: 'Islet (256²)' },
  medium: { wx: 512, wy: 128, wz: 512, label: 'Isle (512²)' },
  large: { wx: 768, wy: 128, wz: 768, label: 'Archipelago (768²)' },
  huge: { wx: 1024, wy: 128, wz: 1024, label: 'Realm (1024²)' },
};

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
  seed: number;
}
