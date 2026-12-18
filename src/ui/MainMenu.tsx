import { useState } from 'react';
import { WORLD_SIZES, QUALITY, type Quality, type WorldSize } from '../engine/config';

export interface MenuChoice {
  size: WorldSize;
  seed: number;
  quality: Quality;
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
  const [quality, setQuality] = useState<Quality>(initial.quality);
  const [seed, setSeed] = useState<string>(String(initial.seed));

  const start = () => {
    const n = Number.parseInt(seed, 10);
    const s = Number.isFinite(n) ? n : hashString(seed);
    onStart({ size, quality, seed: Math.abs(s) % 2147483647 });
  };

  return (
    <div className="menu-root">
      <div className="menu-sky" />
      <div className="menu-panel">
        <h1 className="title">
          Vox<span>Tastic</span>
        </h1>
        <p className="subtitle">An arcane sandbox where every voxel obeys physics</p>
        <ul className="features">
          <li>Ray traced lighting with multi-bounce global illumination</li>
          <li>Burning forests, flowing water, avalanching sand and molten lava</li>
          <li>Ten elemental spells to shape, shatter and regrow the world</li>
        </ul>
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
                <option key={k} value={k}>
                  {WORLD_SIZES[k].label}
                </option>
              ))}
            </select>
          </label>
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
              <button className="ghost" title="Random seed" onClick={() => setSeed(String((Math.random() * 1e9) | 0))}>
                ⟳
              </button>
            </div>
          </label>
        </div>
        <button className="primary" disabled={!supported} onClick={start}>
          Enter the realm
        </button>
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
              <b>{k}</b> {v}
            </span>
          ))}
        </div>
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
