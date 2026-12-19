import { useState } from 'react';
import { QUALITY, type Quality, type Settings } from '../engine/config';
import { SPELLS } from '../engine/Spells';
import { SpellIcon } from './icons';

interface Props {
  settings: Settings;
  onChange(s: Partial<Settings>): void;
  onResume(): void;
  onQuit(): void;
}

type Tab = 'spells' | 'graphics' | 'world' | 'controls';

function Slider(p: { label: string; value: number; min: number; max: number; step: number; fmt?: (v: number) => string; onChange(v: number): void }) {
  return (
    <label className="row">
      <span>{p.label}</span>
      <input type="range" min={p.min} max={p.max} step={p.step} value={p.value} onChange={(e) => p.onChange(Number(e.target.value))} />
      <em>{p.fmt ? p.fmt(p.value) : p.value}</em>
    </label>
  );
}

function Toggle(p: { label: string; value: boolean; onChange(v: boolean): void }) {
  return (
    <label className="row toggle">
      <span>{p.label}</span>
      <input type="checkbox" checked={p.value} onChange={(e) => p.onChange(e.target.checked)} />
      <em>{p.value ? 'on' : 'off'}</em>
    </label>
  );
}

const hhmm = (t: number) => `${String(Math.floor(t)).padStart(2, '0')}:${String(Math.floor((t % 1) * 60)).padStart(2, '0')}`;

export function PauseMenu({ settings: s, onChange, onResume, onQuit }: Props) {
  const [tab, setTab] = useState<Tab>('spells');
  return (
    <div className="pause-root" onClick={(e) => e.target === e.currentTarget && onResume()}>
      <div className="pause-panel vx-panel">
        <div className="pause-head">
          <h2>Grimoire</h2>
          <div className="tabs">
            {(['spells', 'graphics', 'world', 'controls'] as Tab[]).map((t) => (
              <button key={t} className={`vx-btn tab ${tab === t ? 'on' : ''}`} onClick={() => setTab(t)}>
                {t}
              </button>
            ))}
          </div>
        </div>
        <div className="pause-body">
          {tab === 'spells' && (
            <div className="spell-list">
              {SPELLS.map((sp) => (
                <div className="spell-card vx-inset" key={sp.id} style={{ ['--c' as string]: sp.color }}>
                  <div className="icon">
                    <SpellIcon id={sp.id} color={sp.color} />
                  </div>
                  <div>
                    <h4>
                      <kbd>{sp.key}</kbd> {sp.name}
                      <small>
                        {sp.cost}
                        {sp.channel ? '/s' : ''} mana
                      </small>
                    </h4>
                    <p>
                      <b>LMB</b> {sp.primary}
                    </p>
                    {sp.secondary && (
                      <p>
                        <b>RMB</b> {sp.secondary}
                        {sp.secondaryCost ? ` (${sp.secondaryCost})` : ''}
                      </p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
          {tab === 'graphics' && (
            <div className="settings">
              <label className="row">
                <span>Quality preset</span>
                <select value={s.quality} onChange={(e) => onChange({ quality: e.target.value as Quality })}>
                  {(Object.keys(QUALITY) as Quality[]).map((q) => (
                    <option key={q} value={q}>
                      {q}
                    </option>
                  ))}
                </select>
                <em />
              </label>
              <Slider label="Render scale" value={s.renderScale} min={0.3} max={1} step={0.05} fmt={(v) => `${Math.round(v * 100)}%`} onChange={(v) => onChange({ renderScale: v })} />
              <Toggle label="Dynamic resolution" value={s.autoScale} onChange={(v) => onChange({ autoScale: v })} />
              <label className="row">
                <span>GI rays</span>
                <select value={s.giStride} onChange={(e) => onChange({ giStride: Number(e.target.value) })}>
                  <option value={1}>every pixel</option>
                  <option value={2}>half</option>
                  <option value={4}>quarter</option>
                </select>
                <em />
              </label>
              <Slider label="GI ray length" value={s.giDistance} min={32} max={256} step={8} onChange={(v) => onChange({ giDistance: v })} />
              <Toggle label="Smooth GI" value={s.smoothGI} onChange={(v) => onChange({ smoothGI: v })} />
              <Slider label="Bloom" value={s.bloom} min={0} max={0.2} step={0.005} fmt={(v) => v.toFixed(3)} onChange={(v) => onChange({ bloom: v })} />
              <Slider label="Field of view" value={s.fov} min={50} max={110} step={1} fmt={(v) => `${v}°`} onChange={(v) => onChange({ fov: v })} />
              <Toggle label="Performance overlay (F3)" value={s.showStats} onChange={(v) => onChange({ showStats: v })} />
            </div>
          )}
          {tab === 'world' && (
            <div className="settings">
              <Slider label="Time of day" value={s.timeOfDay} min={0} max={23.99} step={0.05} fmt={hhmm} onChange={(v) => onChange({ timeOfDay: v })} />
              <Slider label="Day speed (h/min)" value={s.timeSpeed} min={0} max={12} step={0.1} fmt={(v) => v.toFixed(1)} onChange={(v) => onChange({ timeSpeed: v })} />
              <Slider label="Clouds" value={s.cloudCover} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} onChange={(v) => onChange({ cloudCover: v })} />
              <Slider label="Haze" value={s.fog} min={0} max={4} step={0.05} fmt={(v) => v.toFixed(2)} onChange={(v) => onChange({ fog: v })} />
              <Slider label="Simulation speed" value={s.simSteps} min={0} max={8} step={1} fmt={(v) => (v === 0 ? 'frozen' : `${v} steps`)} onChange={(v) => onChange({ simSteps: v })} />
              <Slider label="Fire spread" value={s.fireSpread} min={0} max={0.6} step={0.01} fmt={(v) => v.toFixed(2)} onChange={(v) => onChange({ fireSpread: v })} />
              <Toggle label="Archmage (infinite mana)" value={s.creative} onChange={(v) => onChange({ creative: v })} />
              <Slider label="Volume" value={s.volume} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} onChange={(v) => onChange({ volume: v })} />
            </div>
          )}
          {tab === 'controls' && (
            <div className="settings controls">
              <Slider label="Mouse sensitivity" value={s.sensitivity} min={0.2} max={3} step={0.05} fmt={(v) => v.toFixed(2)} onChange={(v) => onChange({ sensitivity: v })} />
              <Toggle label="Invert Y" value={s.invertY} onChange={(v) => onChange({ invertY: v })} />
              <table>
                <tbody>
                  {[
                    ['W A S D', 'Move'],
                    ['Space', 'Jump / swim up / rise'],
                    ['Shift', 'Sprint'],
                    ['Ctrl / Z', 'Descend while levitating'],
                    ['F', 'Toggle levitation'],
                    ['1 – 0 / wheel', 'Choose spell'],
                    ['Left mouse', 'Cast (hold for channeled spells)'],
                    ['Right mouse', 'Alternate cast'],
                    ['Q', 'Blink to the surface you look at'],
                    ['C', 'Toggle Archmage mode'],
                    ['[  ]', 'Shift time of day'],
                    ['R', 'Return to spawn'],
                    ['F3', 'Performance overlay'],
                    ['Esc', 'This menu'],
                  ].map(([k, v]) => (
                    <tr key={k}>
                      <td>
                        <kbd>{k}</kbd>
                      </td>
                      <td>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        <div className="pause-foot">
          <button className="vx-btn ghost" onClick={onQuit}>
            New world
          </button>
          <button className="vx-btn primary" onClick={onResume}>
            Resume
          </button>
        </div>
      </div>
    </div>
  );
}
