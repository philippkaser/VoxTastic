// Voxel-styled UI building blocks: cube-rendered logo and diorama, pixelated icons, segmented bars.
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type JSX } from 'react';

// ---------------------------------------------------------------- colour helpers
type RGB = [number, number, number];
const hex = (h: string): RGB => {
  const n = Number.parseInt(h.replace('#', ''), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const css = (c: RGB, k = 1) => `rgb(${c.map((v) => Math.max(0, Math.min(255, Math.round(v * k)))).join(',')})`;
const mixc = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
function hash(x: number, y: number, z: number) {
  let h = (x * 374761393 + y * 668265263 + z * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

// ---------------------------------------------------------------- voxel logo (oblique projection)
const GLYPHS: Record<string, string[]> = {
  V: ['1...1', '1...1', '1...1', '1...1', '.1.1.', '.1.1.', '..1..'],
  O: ['.111.', '1...1', '1...1', '1...1', '1...1', '1...1', '.111.'],
  X: ['1...1', '1...1', '.1.1.', '..1..', '.1.1.', '1...1', '1...1'],
  T: ['11111', '..1..', '..1..', '..1..', '..1..', '..1..', '..1..'],
  A: ['.111.', '1...1', '1...1', '11111', '1...1', '1...1', '1...1'],
  S: ['.1111', '1....', '1....', '.111.', '....1', '....1', '1111.'],
  I: ['111', '.1.', '.1.', '.1.', '.1.', '.1.', '111'],
  C: ['.1111', '1....', '1....', '1....', '1....', '1....', '.1111'],
};

interface LogoCube {
  x: number;
  y: number;
  z: number;
  top: RGB;
  front: RGB;
  side: RGB;
  letter: number;
}

/** "VOXTASTIC" built from cubes: grass-and-dirt blocks for VOX, arcane crystal for TASTIC. */
export const VoxelLogo = memo(function VoxelLogo({ size = 9, className = '' }: { size?: number; className?: string }) {
  const { polys, w, h } = useMemo(() => {
    const word = 'VOXTASTIC';
    const cubes: LogoCube[] = [];
    const occ = new Set<string>();
    let cx = 0;
    const depth = 2;
    for (let li = 0; li < word.length; li++) {
      const g = GLYPHS[word[li]];
      const gw = g[0].length;
      const arcane = li >= 3;
      for (let gy = 0; gy < 7; gy++)
        for (let gx = 0; gx < gw; gx++) {
          if (g[gy][gx] !== '1') continue;
          const y = 6 - gy;
          const topRow = gy === 0 || g[gy - 1][gx] !== '1';
          for (let z = 0; z < depth; z++) {
            const n = hash(cx + gx, y, z) * 0.16 - 0.08;
            let top: RGB, front: RGB;
            if (!arcane) {
              // grass-topped earth
              top = mixc(hex('#7bd34a'), hex('#4f9e2c'), 0.5 + n * 3);
              front = topRow ? mixc(hex('#5fb236'), hex('#3d8a24'), 0.5 + n * 3) : mixc(hex('#9a6a3e'), hex('#7a4f2b'), 0.5 + n * 3);
            } else {
              top = mixc(hex('#e3c8ff'), hex('#b68cff'), 0.5 + n * 3);
              front = mixc(hex('#9b6bff'), hex('#7442e6'), 0.5 + n * 3 + (gy / 7) * 0.4);
            }
            cubes.push({ x: cx + gx, y, z, top, front, side: front, letter: li });
            occ.add(`${cx + gx},${y},${z}`);
          }
        }
      cx += gw + (li === 2 ? 2 : 1);
    }
    // oblique: depth goes up-right
    const s = size;
    const dz = 0.5;
    const P = (x: number, y: number, z: number): [number, number] => [x * s + z * s * dz, (7 - y) * s - z * s * dz];
    const pts = (a: [number, number][]) => a.map((p) => `${(p[0] + 2).toFixed(1)},${(p[1] + depth * s * dz + 2).toFixed(1)}`).join(' ');
    const out: JSX.Element[] = [];
    cubes.sort((a, b) => b.z - a.z || a.x - b.x || a.y - b.y);
    let k = 0;
    for (const c of cubes) {
      const { x, y, z } = c;
      const faces: JSX.Element[] = [];
      if (!occ.has(`${x},${y + 1},${z}`))
        faces.push(<polygon key="t" points={pts([P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)])} fill={css(c.top)} />);
      if (!occ.has(`${x + 1},${y},${z}`))
        faces.push(<polygon key="r" points={pts([P(x + 1, y, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x + 1, y, z + 1)])} fill={css(c.side, 0.62)} />);
      if (!occ.has(`${x},${y},${z - 1}`))
        faces.push(<polygon key="f" points={pts([P(x, y, z), P(x + 1, y, z), P(x + 1, y + 1, z), P(x, y + 1, z)])} fill={css(c.front, 0.92)} />);
      if (faces.length) out.push(<g key={k++} className={`lg l${c.letter}`}>{faces}</g>);
    }
    return { polys: out, w: cx * s + depth * s * dz + 4, h: 7 * s + depth * s * dz + 4 };
  }, [size]);
  return (
    <svg className={`voxel-logo ${className}`} viewBox={`0 0 ${w} ${h}`} width={w} height={h} shapeRendering="crispEdges" aria-label="VoxTastic">
      {polys}
    </svg>
  );
});

// ---------------------------------------------------------------- isometric diorama
interface IsoCube {
  x: number;
  y: number;
  z: number;
  c: RGB;
  glow?: boolean;
  water?: boolean;
}

function islandCubes(seed: number): IsoCube[] {
  const N = 14;
  const cubes: IsoCube[] = [];
  const rnd = (a: number, b: number) => hash(a + seed * 13, b, seed);
  const heights: number[][] = [];
  for (let x = 0; x < N; x++) {
    heights.push([]);
    for (let z = 0; z < N; z++) {
      const dx = (x - N / 2 + 0.5) / (N / 2);
      const dz = (z - N / 2 + 0.5) / (N / 2);
      const r = Math.hypot(dx, dz) + (rnd(x, z) - 0.5) * 0.18;
      let h = Math.round((1 - r) * 6 + Math.sin(x * 0.9) * 0.6 + Math.cos(z * 0.7) * 0.6);
      if (r > 0.98) h = 0;
      heights[x].push(Math.max(0, Math.min(6, h)));
    }
  }
  const sea = 1;
  for (let x = 0; x < N; x++)
    for (let z = 0; z < N; z++) {
      const h = heights[x][z];
      for (let y = 0; y <= Math.max(h, 0); y++) {
        const top = y === h;
        let c: RGB;
        if (h <= sea + 1) c = top ? hex('#e9d08a') : hex('#cfb06a');
        else if (top) c = h >= 5 ? hex('#a9b0b8') : hex('#5cb83a');
        else if (y >= h - 1) c = hex('#8a5b33');
        else c = hex('#7d7f86');
        const n = (rnd(x * 7 + y, z * 3) - 0.5) * 0.16;
        cubes.push({ x, y, z, c: [c[0] * (1 + n), c[1] * (1 + n), c[2] * (1 + n)] });
      }
      if (h < sea + 1) for (let y = h + 1; y <= sea; y++) cubes.push({ x, y, z, c: hex('#2f8fd0'), water: true });
    }
  // trees, a crystal and a lava pool
  const tree = (tx: number, tz: number, leaf: string, tall: number) => {
    const b = heights[tx][tz];
    for (let y = b + 1; y <= b + tall; y++) cubes.push({ x: tx, y, z: tz, c: hex('#6b4423') });
    for (let dx = -1; dx <= 1; dx++)
      for (let dz = -1; dz <= 1; dz++)
        for (let dy = 0; dy <= 1; dy++) {
          if (Math.abs(dx) + Math.abs(dz) + dy > 2) continue;
          const n = (rnd(tx + dx, tz + dz + dy * 5) - 0.5) * 0.22;
          const lc = hex(leaf);
          cubes.push({ x: tx + dx, y: b + tall + dy, z: tz + dz, c: [lc[0] * (1 + n), lc[1] * (1 + n), lc[2] * (1 + n)] });
        }
  };
  tree(5, 4, '#3f9a33', 3);
  tree(9, 7, '#4caf3a', 2);
  tree(4, 9, '#b07cff', 3);
  const cb = heights[8][3];
  cubes.push({ x: 8, y: cb + 1, z: 3, c: hex('#7fe8ff'), glow: true }, { x: 8, y: cb + 2, z: 3, c: hex('#b8f4ff'), glow: true });
  const lb = heights[7][10];
  cubes.push({ x: 7, y: lb, z: 10, c: hex('#ff6a1a'), glow: true }, { x: 6, y: heights[6][10], z: 10, c: hex('#ff8a2a'), glow: true });
  return cubes;
}

export const VoxelIsland = memo(function VoxelIsland({ size = 18, seed = 3 }: { size?: number; seed?: number }) {
  const svg = useMemo(() => {
    const cubes = islandCubes(seed);
    const occ = new Map<string, IsoCube>();
    for (const c of cubes) occ.set(`${c.x},${c.y},${c.z}`, c);
    const all = [...occ.values()];
    const A = size * 0.866;
    const B = size * 0.5;
    const C = size;
    const P = (x: number, y: number, z: number): [number, number] => [(x - z) * A, (x + z) * B - y * C];
    let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
    for (const c of all)
      for (const p of [P(c.x, c.y + 1, c.z), P(c.x + 1, c.y, c.z + 1), P(c.x + 1, c.y + 1, c.z), P(c.x, c.y + 1, c.z + 1)]) {
        minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
        minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
      }
    const pts = (a: [number, number][]) => a.map((p) => `${(p[0] - minX + 2).toFixed(1)},${(p[1] - minY + 2).toFixed(1)}`).join(' ');
    all.sort((a, b) => a.x + a.z - (b.x + b.z) || a.y - b.y || a.x - b.x);
    const solid = (x: number, y: number, z: number, self: IsoCube) => {
      const o = occ.get(`${x},${y},${z}`);
      return !!o && (!o.water || self.water);
    };
    const out: JSX.Element[] = [];
    all.forEach((c, i) => {
      const { x, y, z } = c;
      const f: JSX.Element[] = [];
      const op = c.water ? 0.78 : 1;
      if (!solid(x, y + 1, z, c))
        f.push(<polygon key="t" points={pts([P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)])} fill={css(c.c, c.glow ? 1.2 : 1.08)} />);
      if (!solid(x + 1, y, z, c))
        f.push(<polygon key="x" points={pts([P(x + 1, y, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x + 1, y, z + 1)])} fill={css(c.c, c.glow ? 1 : 0.72)} />);
      if (!solid(x, y, z + 1, c))
        f.push(<polygon key="z" points={pts([P(x, y, z + 1), P(x + 1, y, z + 1), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)])} fill={css(c.c, c.glow ? 0.9 : 0.55)} />);
      if (f.length) out.push(<g key={i} opacity={op} className={c.glow ? 'glow' : undefined}>{f}</g>);
    });
    return { out, w: maxX - minX + 4, h: maxY - minY + 4 };
  }, [size, seed]);
  return (
    <svg className="voxel-island" viewBox={`0 0 ${svg.w} ${svg.h}`} width={svg.w} height={svg.h} shapeRendering="crispEdges">
      {svg.out}
    </svg>
  );
});

// ---------------------------------------------------------------- pixelated icons
const pixelCache = new Map<string, string>();

/**
 * Renders a vector glyph once into a tiny grid, snaps it to hard pixels, adds a dark outline and a
 * bevel highlight, then shows it scaled up with nearest-neighbour filtering: a voxel-style sprite.
 */
export function PixelIcon({ id, color, children, grid = 20 }: { id: string; color: string; children: JSX.Element; grid?: number }) {
  const key = `${id}|${color}|${grid}`;
  const [url, setUrl] = useState(() => pixelCache.get(key) ?? '');
  const [failed, setFailed] = useState(false);
  const holder = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (url || failed || !holder.current) return;
    const svgEl = holder.current.querySelector('svg');
    if (!svgEl) return;
    let alive = true;
    // thicken strokes so they survive being snapped to a ~20 px grid
    const src = new XMLSerializer()
      .serializeToString(svgEl)
      .replace(/stroke-width="([\d.]+)"/g, (_m, v) => `stroke-width="${(Number(v) * 1.8).toFixed(2)}"`)
      // the root carries width/height="100%": replace them (a duplicate attribute would make the SVG unparsable)
      .replace(/^<svg[^>]*>/, (tag) => tag.replace(/\s(width|height)="[^"]*"/g, '').replace('<svg', `<svg width="${grid}" height="${grid}"`));
    const img = new Image();
    img.onload = () => {
      if (!alive) return;
      const out = pixelate(img, grid, hex(color));
      pixelCache.set(key, out);
      setUrl(out);
    };
    img.onerror = () => alive && setFailed(true);
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(src);
    return () => {
      alive = false;
    };
  }, [key, url, failed, grid, color]);
  return (
    <span className="pixel-icon">
      {url ? (
        <img src={url} alt="" draggable={false} />
      ) : (
        <div ref={holder} className={`pixel-src${failed ? ' show' : ''}`}>
          {children}
        </div>
      )}
    </span>
  );
}

function pixelate(img: HTMLImageElement, n: number, base: RGB): string {
  const cv = document.createElement('canvas');
  cv.width = n;
  cv.height = n;
  const g = cv.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(img, 0, 0, n, n);
  const d = g.getImageData(0, 0, n, n);
  const a = d.data;
  const kind = new Uint8Array(n * n); // 0 empty, 1 fill (faint), 2 solid
  for (let i = 0; i < n * n; i++) {
    const al = a[i * 4 + 3] / 255;
    kind[i] = al > 0.42 ? 2 : al > 0.12 ? 1 : 0;
  }
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= n || y >= n ? 0 : kind[y * n + x]);
  const out = g.createImageData(n, n);
  const o = out.data;
  const dark = mixc(base, [8, 6, 16], 0.78);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const k = kind[i];
      let c: RGB | null = null;
      if (k === 2) {
        const lit = at(x - 1, y) === 0 || at(x, y - 1) === 0;
        const shade = at(x + 1, y) === 0 || at(x, y + 1) === 0;
        c = [a[i * 4], a[i * 4 + 1], a[i * 4 + 2]];
        if (lit) c = mixc(c, [255, 255, 255], 0.35);
        else if (shade) c = mixc(c, [0, 0, 0], 0.25);
      } else if (k === 1) c = mixc(base, [0, 0, 0], 0.45);
      else if (at(x - 1, y) || at(x + 1, y) || at(x, y - 1) || at(x, y + 1)) c = dark;
      if (c) {
        o[i * 4] = c[0];
        o[i * 4 + 1] = c[1];
        o[i * 4 + 2] = c[2];
        o[i * 4 + 3] = 255;
      }
    }
  g.putImageData(out, 0, 0);
  return cv.toDataURL('image/png');
}

// ---------------------------------------------------------------- segmented bar
export function SegBar({ value, max, segments = 20, kind, label }: { value: number; max: number; segments?: number; kind: string; label: string }) {
  const f = Math.max(0, Math.min(1, value / max)) * segments;
  const cells = [];
  for (let i = 0; i < segments; i++) {
    const fill = Math.max(0, Math.min(1, f - i));
    cells.push(<i key={i} className={fill >= 1 ? 'on' : fill > 0 ? 'part' : ''} style={fill > 0 && fill < 1 ? { ['--p' as string]: fill } : undefined} />);
  }
  return (
    <div className={`segbar ${kind}`}>
      <div className="cells">{cells}</div>
      <span>{label}</span>
    </div>
  );
}

/** Small blinking pixel sun / moon for the clock. */
export function PixelSunMoon({ night }: { night: boolean }) {
  const rows = night
    ? ['..kkk..', '.kwwkk.', 'kwwk...', 'kwwk...', 'kwwk...', '.kwwkk.', '..kkk..']
    : ['...y...', '.y.y.y.', '..ooo..', 'yooooy.', '..ooo..', '.y.y.y.', '...y...'];
  const col: Record<string, string> = { k: '#2b2440', w: '#e8eefc', y: '#ffd34d', o: '#ffb21e' };
  return (
    <svg className="pixel-sun" viewBox="0 0 7 7" width={14} height={14} shapeRendering="crispEdges">
      {rows.flatMap((r, y) => [...r].map((ch, x) => (ch === '.' ? null : <rect key={`${x},${y}`} x={x} y={y} width={1} height={1} fill={col[ch]} />)))}
    </svg>
  );
}

/** Hook: true for one animation cycle after `v` changes (used for hotbar "pop"). */
export function usePulse(v: unknown, ms = 220) {
  const [on, setOn] = useState(false);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    setOn(true);
    const t = setTimeout(() => setOn(false), ms);
    return () => clearTimeout(t);
  }, [v, ms]);
  return on;
}
