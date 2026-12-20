import { useCallback, useEffect, useRef, useState } from 'react';
import { Engine, type HudState } from './engine/Engine';
import { GPUContext } from './engine/gpu';
import { defaultSettings, type Settings } from './engine/config';
import { MainMenu, type MenuChoice } from './ui/MainMenu';
import { Hud } from './ui/Hud';
import { PauseMenu } from './ui/PauseMenu';
import { SegBar, VoxelLogo } from './ui/voxel';

type Phase = 'menu' | 'loading' | 'game' | 'error';

const SETTINGS_KEY = 'voxtastic.settings.v1';
const CHOICE_KEY = 'voxtastic.world.v1';

function loadJSON<T>(key: string, fallback: T): T {
  try {
    const s = localStorage.getItem(key);
    if (s) return { ...fallback, ...JSON.parse(s) };
  } catch {
    /* ignore */
  }
  return fallback;
}

const params = new URLSearchParams(location.search);
let autoStarted = false;

export default function App() {
  const [phase, setPhase] = useState<Phase>('menu');
  const [progress, setProgress] = useState({ p: 0, msg: '' });
  const [error, setError] = useState('');
  const [hud, setHud] = useState<HudState | null>(null);
  const [locked, setLocked] = useState(false);
  const [entered, setEntered] = useState(false);
  const [toasts, setToasts] = useState<{ id: number; msg: string }[]>([]);
  const [settings, setSettings] = useState<Settings>(() => loadJSON(SETTINGS_KEY, defaultSettings('high')));
  const [choice, setChoice] = useState<MenuChoice>(() =>
    loadJSON<MenuChoice>(CHOICE_KEY, { size: 'small', detail: 3, seed: (Math.random() * 1e9) | 0, quality: 'high' }),
  );
  const [showStats, setShowStats] = useState(settings.showStats);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<Engine | null>(null);
  const toastId = useRef(0);
  const supported = GPUContext.supported();

  const toast = useCallback((msg: string) => {
    const id = ++toastId.current;
    setToasts((t) => [...t.filter((x) => x.msg !== msg).slice(-3), { id, msg }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 2600);
  }, []);

  const start = useCallback(
    async (c: MenuChoice) => {
      setChoice(c);
      localStorage.setItem(CHOICE_KEY, JSON.stringify(c));
      const base = loadJSON(SETTINGS_KEY, defaultSettings(c.quality));
      const s: Settings = base.quality === c.quality ? base : { ...defaultSettings(c.quality), ...pickPersonal(base) };
      if (params.get('scale')) s.renderScale = Number(params.get('scale'));
      if (params.get('time')) s.timeOfDay = Number(params.get('time'));
      // testing hook: ?s_<setting>=<number|true|false>
      for (const [k, v] of params) {
        if (k.startsWith('s_') && k.slice(2) in s) {
          (s as unknown as Record<string, unknown>)[k.slice(2)] = v === 'true' ? true : v === 'false' ? false : Number(v);
        }
      }
      setSettings(s);
      setPhase('loading');
      setEntered(false);
      setProgress({ p: 0, msg: 'Preparing' });
      await new Promise((r) => requestAnimationFrame(r));
      const canvas = canvasRef.current!;
      const engine = new Engine(canvas, { size: c.size, detail: c.detail ?? 3, seed: c.seed }, s, {
        onHud: (h) => setHud(h),
        onToast: toast,
        onLockChange: (l) => {
          setLocked(l);
          if (l) setEntered(true);
        },
        onError: (m) => {
          console.error(m);
        },
        onDeath: () => {},
      });
      engineRef.current = engine;
      (window as unknown as { __engine: Engine }).__engine = engine;
      try {
        await engine.init((p, msg) => setProgress({ p, msg }));
        engine.start();
        setPhase('game');
        if (params.has('nolock')) engine.unpause();
      } catch (e) {
        console.error(e);
        setError(String((e as Error).message ?? e));
        setPhase('error');
        engine.dispose();
        engineRef.current = null;
      }
    },
    [toast],
  );

  useEffect(() => {
    if (params.has('autostart') && supported && !autoStarted) {
      autoStarted = true;
      start({
        size: (params.get('size') as MenuChoice['size']) ?? 'small',
        detail: (Number(params.get('detail') ?? 2) || 2) as MenuChoice['detail'],
        quality: (params.get('quality') as MenuChoice['quality']) ?? 'low',
        seed: Number(params.get('seed') ?? 1337),
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'F3') {
        e.preventDefault();
        setShowStats((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const changeSettings = useCallback((p: Partial<Settings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...p };
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      return next;
    });
    engineRef.current?.setSettings(p);
    if (p.showStats !== undefined) setShowStats(p.showStats);
  }, []);

  const quit = useCallback(() => {
    engineRef.current?.dispose();
    engineRef.current = null;
    setHud(null);
    setPhase('menu');
  }, []);

  const resume = useCallback(() => engineRef.current?.lock(), []);

  // keep live settings (time of day) in sync when the menu opens
  const liveSettings = engineRef.current ? { ...settings, timeOfDay: engineRef.current.time } : settings;

  return (
    <div className="app">
      <canvas ref={canvasRef} className="view" onClick={() => phase === 'game' && !locked && resume()} />
      {phase === 'menu' && <MainMenu onStart={start} supported={supported} initial={choice} />}
      {phase === 'loading' && (
        <div className="loading">
          <VoxelLogo size={8} />
          <SegBar kind="progress" value={progress.p} max={1} segments={24} label={`${Math.round(progress.p * 100)}%`} />
          <p>{progress.msg}…</p>
        </div>
      )}
      {phase === 'error' && (
        <div className="loading">
          <h2>The spell fizzled</h2>
          <pre className="err vx-panel">{error}</pre>
          <button className="vx-btn primary" onClick={() => setPhase('menu')}>
            Back
          </button>
        </div>
      )}
      {phase === 'game' && (
        <>
          <Hud hud={hud} toasts={toasts} showStats={showStats} onSelect={(i) => engineRef.current?.selectSpell(i)} />
          {!locked && !params.has('nolock') && !entered && (
            <div className="enter" onClick={resume}>
              <div className="enter-card vx-panel">
                <h2>The world awaits</h2>
                <p>Click to enter · Esc opens the grimoire</p>
                <div className="enter-keys">
                  <span><kbd>WASD</kbd> move</span>
                  <span><kbd>LMB</kbd> cast</span>
                  <span><kbd>RMB</kbd> alt cast</span>
                  <span><kbd>1–0</kbd> spells</span>
                  <span><kbd>Q</kbd> blink</span>
                  <span><kbd>F</kbd> fly</span>
                </div>
              </div>
            </div>
          )}
          {!locked && !params.has('nolock') && entered && (
            <PauseMenu settings={liveSettings} onChange={changeSettings} onResume={resume} onQuit={quit} />
          )}
        </>
      )}
    </div>
  );
}

function pickPersonal(s: Settings): Partial<Settings> {
  return { fov: s.fov, sensitivity: s.sensitivity, invertY: s.invertY, volume: s.volume, showStats: s.showStats };
}
