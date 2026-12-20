import { useEffect, useState } from 'react';
import { VoxelIsland, VoxelLogo } from './voxel';
import { WORLD_SIZES, QUALITY, DETAILS, worldShape, voxelBytes, shapeSupported, type Detail, type Quality, type WorldSize } from '../engine/config';

export interface MenuChoice {
  size: WorldSize;
  detail: Detail;
  seed: number;
  quality: Quality;
}

/** Largest single buffer the GPU will give us (null while unknown). */
function useGpuLimit(): number | null {
  const [limit, setLimit] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    gpu
      ?.requestAdapter({ powerPreference: 'high-performance' })
      .then((a) => {
        if (live && a) setLimit(Math.min(a.limits.maxStorageBufferBindingSize, a.limits.maxBufferSize));
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, []);
  return limit;
}

const mb = (b: number) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : `${Math.round(b / 2 ** 20)} MB`);

export function fits(size: WorldSize, detail: Detail, limit: number | null): boolean {
  const sh = worldShape(size, detail);
  return shapeSupported(sh) && (limit === null || voxelBytes(sh) <= limit);
}

interface Props {
  onStart(c: MenuChoice): void;
  supported: boolean;
  initial: MenuChoice;
}

const QUALITY_LABEL: Record<Quality, string> = {
  low: 'Low — integrated GPUs',
  medium: 'Medium — laptops',
  high: 'High — desktop GPUs',
  ultra: 'Ultra — full res, GI every pixel',
};

export function MainMenu({ onStart, supported, initial }: Props) {
  const [size, setSize] = useState<WorldSize>(initial.size);
  const [detail, setDetail] = useState<Detail>(initial.detail ?? 2);
  const [quality, setQuality] = useState<Quality>(initial.quality);
  const [seed, setSeed] = useState<string>(String(initial.seed));
  const limit = useGpuLimit();
  const ok = fits(size, detail, limit);
  // once the GPU's buffer limit is known, step down to the finest voxels this world still fits in
  useEffect(() => {
    if (limit === null || fits(size, detail, limit)) return;
    for (let d = detail - 1; d >= 1; d--) {
      if (fits(size, d as Detail, limit)) {
        setDetail(d as Detail);
        return;
      }
    }
  }, [limit, size, detail]);
  const shape = worldShape(size, detail);

  const start = () => {
    const n = Number.parseInt(seed, 10);
    const s = Number.isFinite(n) ? n : hashString(seed);
    onStart({ size, detail, quality, seed: Math.abs(s) % 2147483647 });
  };

  return (
    <div className="menu-root">
      <div className="menu-sky">
        <div className="pix-cloud c1" />
        <div className="pix-cloud c2" />
        <div className="pix-cloud c3" />
      </div>
      <header className="menu-head">
        <VoxelLogo size={11} className="big" />
        <p className="subtitle">An arcane sandbox where every voxel obeys physics</p>
      </header>
      <div className="menu-main">
        <div className="menu-panel vx-panel">
          {!supported && (
            <div className="warn">
              Your browser does not expose <b>WebGPU</b>. Use a recent Chrome, Edge or Safari (macOS 26+), or Firefox with WebGPU
              enabled.
            </div>
          )}
          <div className="form">
            <label>
              <span>World</span>
              <select value={size} onChange={(e) => setSize(e.target.value as WorldSize)}>
                {(Object.keys(WORLD_SIZES) as WorldSize[]).map((k) => (
                  <option key={k} value={k} disabled={!fits(k, 1, limit)}>
                    {WORLD_SIZES[k].label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Voxels</span>
              <select value={detail} onChange={(e) => setDetail(Number(e.target.value) as Detail)}>
                {([1, 2, 3, 4] as Detail[]).map((d) => (
                  <option key={d} value={d} disabled={!fits(size, d, limit)}>
                    {DETAILS[d].label}
                  </option>
                ))}
              </select>
            </label>
            <div className={`world-info${ok ? '' : ' bad'}`}>
              {shape.wx}×{shape.wy}×{shape.wz} · {mb(voxelBytes(shape))}
              {ok ? ` · ${DETAILS[detail].hint}` : ' · too large for this GPU'}
            </div>
            <label>
              <span>Quality</span>
              <select value={quality} onChange={(e) => setQuality(e.target.value as Quality)}>
                {(Object.keys(QUALITY) as Quality[]).map((k) => (
                  <option key={k} value={k}>
                    {QUALITY_LABEL[k]}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Seed</span>
              <div className="seed-row">
                <input value={seed} onChange={(e) => setSeed(e.target.value)} spellCheck={false} />
                <button className="vx-btn ghost square" title="Random seed" onClick={() => setSeed(String((Math.random() * 1e9) | 0))}>
                  ⟳
                </button>
              </div>
            </label>
          </div>
          <button className="vx-btn primary big" disabled={!supported || !ok} onClick={start}>
            Enter the realm
          </button>
        </div>
        <div className="menu-art">
          <div className="island-bob">
            <VoxelIsland size={20} />
          </div>
          <ul className="features">
            <li>Ray traced light with multi-bounce GI</li>
            <li>Burning forests, flowing water, sliding sand, molten lava</li>
            <li>Ten elemental spells to shape, shatter and regrow the world</li>
          </ul>
        </div>
      </div>
      <div className="controls-mini">
        {[
          ['WASD', 'move'],
          ['Space', 'jump'],
          ['F', 'levitate'],
          ['1–0', 'spells'],
          ['LMB/RMB', 'cast'],
          ['Q', 'blink'],
          ['Esc', 'grimoire'],
        ].map(([k, v]) => (
          <span key={k}>
            <kbd>{k}</kbd> {v}
          </span>
        ))}
      </div>
    </div>
  );
}

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
