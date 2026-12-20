import type { HudState } from '../engine/Engine';
import { SPELLS } from '../engine/Spells';
import { SpellIcon } from './icons';
import { PixelSunMoon, SegBar } from './voxel';

interface Props {
  hud: HudState | null;
  toasts: { id: number; msg: string }[];
  showStats: boolean;
  onSelect(i: number): void;
}

function clock(t: number) {
  const h = Math.floor(t);
  const m = Math.floor((t - h) * 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

export function Hud({ hud, toasts, showStats, onSelect }: Props) {
  if (!hud) return null;
  const sel = SPELLS[hud.selected];
  const night = hud.timeOfDay < 6 || hud.timeOfDay > 18.5;
  return (
    <div className="hud">
      <div className={`crosshair ${hud.channeling ? 'active' : ''}`} style={{ color: sel.color }}>
        <i className="n" />
        <i className="s" />
        <i className="e" />
        <i className="w" />
        <i className="c" />
      </div>
      {hud.target && (
        <div className="target-label">
          {hud.target}
          <span>{hud.targetDist.toFixed(0)}m</span>
        </div>
      )}

      <div className="topright">
        <div className="clock">
          <PixelSunMoon night={night} />
          {clock(hud.timeOfDay)}
        </div>
        <div className="badges">
          {hud.flying && <span className="badge">Levitating</span>}
          {hud.creative && <span className="badge gold">Archmage</span>}
        </div>
      </div>

      {hud.hazard && <div className="hazard">{hud.hazard}</div>}

      <div className="bottom">
        <div className="spell-name" style={{ color: sel.color }}>
          {sel.name}
          <small>
            LMB: {sel.primary}
            {sel.secondary ? ` · RMB: ${sel.secondary}` : ''}
          </small>
        </div>
        <div className="bars">
          <SegBar kind="health" value={hud.health} max={100} label={String(Math.ceil(Math.max(0, hud.health)))} />
          <SegBar kind="mana" value={hud.mana} max={hud.maxMana} label={hud.creative ? '∞' : String(Math.floor(hud.mana))} />
        </div>
        <div className="hotbar">
          {SPELLS.map((s, i) => (
            <button
              key={s.id}
              className={`slot ${i === hud.selected ? 'sel' : ''}`}
              style={{ ['--c' as string]: s.color }}
              onClick={() => onSelect(i)}
              title={s.name}
            >
              <div className="icon">
                <SpellIcon id={s.id} color={s.color} />
              </div>
              <span className="key">{s.key}</span>
              {hud.cooldowns[i] > 0 && <div className="cd" style={{ height: `${hud.cooldowns[i] * 100}%` }} />}
              {!hud.creative && hud.mana < s.cost && !s.channel && <div className="nomana" />}
            </button>
          ))}
        </div>
      </div>

      <div className="toasts">
        {toasts.map((t) => (
          <div key={t.id} className="toast">
            {t.msg}
          </div>
        ))}
      </div>

      {showStats && (
        <div className="stats">
          <div>
            <b>{hud.fps.toFixed(0)}</b> fps · {hud.frameMs.toFixed(1)} ms
          </div>
          <div>
            render {hud.resolution[0]}×{hud.resolution[1]} ({(hud.renderScale * 100).toFixed(0)}%)
          </div>
          {hud.gpuMs && (
            <div>
              gpu sim {hud.gpuMs.sim.toFixed(1)} · trace {hud.gpuMs.trace.toFixed(1)} · gi {hud.gpuMs.denoise.toFixed(1)} · post {hud.gpuMs.post.toFixed(1)} ms
            </div>
          )}
          <div>active bricks {hud.activeBricks.toLocaleString()}</div>
          <div>debris particles {hud.particles.toLocaleString()}</div>
          <div>rigid bodies {hud.bodies}</div>
          <div>
            pos {hud.pos.map((v) => v.toFixed(1)).join(', ')}
          </div>
          {hud.gpuName && <div className="dim">{hud.gpuName}</div>}
        </div>
      )}
    </div>
  );
}
