// Hand-drawn SVG spell glyphs.
import type { JSX } from 'react';
import { PixelIcon } from './voxel';

const S = (p: { children: React.ReactNode; color: string }) => (
  <svg viewBox="0 0 48 48" width="100%" height="100%" fill="none" stroke={p.color} strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round">
    {p.children}
  </svg>
);

export const SPELL_ICONS: Record<string, (color: string) => JSX.Element> = {
  fireball: (c) => (
    <S color={c}>
      <path d="M24 42c-8 0-13-6-13-13 0-6 4-10 7-14 0 4 2 6 4 7-1-6 2-12 8-16-1 5 1 8 4 11 3 3 5 7 5 12 0 7-6 13-15 13z" fill={c} fillOpacity={0.25} />
      <path d="M24 42c-4 0-6-3-6-6 0-3 3-5 4-8 1 3 3 4 4 3 1 2 4 3 4 6 0 3-2 5-6 5z" />
    </S>
  ),
  lightning: (c) => (
    <S color={c}>
      <path d="M27 4 12 27h10l-4 17 18-25H25l2-15z" fill={c} fillOpacity={0.25} />
    </S>
  ),
  meteor: (c) => (
    <S color={c}>
      <circle cx={30} cy={30} r={9} fill={c} fillOpacity={0.3} />
      <path d="M23 23 6 6M26 20 14 6M20 26 6 14M33 26a4 4 0 0 1 1 5" />
    </S>
  ),
  disintegrate: (c) => (
    <S color={c}>
      <path d="M6 24h18" strokeWidth={4} />
      <path d="M28 24h2M33 20h2M33 28h2M38 17h2M38 31h2M38 24h3M43 21h1M43 27h1" />
      <circle cx={8} cy={24} r={4} fill={c} fillOpacity={0.35} />
    </S>
  ),
  telekinesis: (c) => (
    <S color={c}>
      <path d="M24 8c9 0 16 7 16 16s-7 16-16 16" />
      <path d="M24 14c5.5 0 10 4.5 10 10s-4.5 10-10 10S14 29.5 14 24" />
      <path d="M24 20a4 4 0 1 1-4 4" />
      <rect x={6} y={30} width={6} height={6} fill={c} fillOpacity={0.3} />
      <rect x={10} y={10} width={5} height={5} fill={c} fillOpacity={0.3} />
    </S>
  ),
  water: (c) => (
    <S color={c}>
      <path d="M24 6c6 9 12 15 12 23a12 12 0 0 1-24 0c0-8 6-14 12-23z" fill={c} fillOpacity={0.25} />
      <path d="M18 30a6 6 0 0 0 6 6" />
    </S>
  ),
  sand: (c) => (
    <S color={c}>
      <path d="M6 40h36M10 40l8-12 6 6 8-14 10 20" fill={c} fillOpacity={0.2} />
      <path d="M30 6v2M26 10v2M34 11v2M30 15v2" />
    </S>
  ),
  lava: (c) => (
    <S color={c}>
      <path d="M8 40 18 16l6 8 4-12 12 28z" fill={c} fillOpacity={0.25} />
      <path d="M22 6c0 3-3 3-3 6M30 4c0 3 2 4 1 6" />
      <path d="M14 34c4-2 8 2 12 0s8-2 10 0" />
    </S>
  ),
  frost: (c) => (
    <S color={c}>
      <path d="M24 4v40M7 14l34 20M7 34l34-20" />
      <path d="M20 8l4 4 4-4M20 40l4-4 4 4M9 20l5-1-2-5M39 28l-5 1 2 5M9 28l5 1-2 5M39 20l-5-1 2-5" />
    </S>
  ),
  growth: (c) => (
    <S color={c}>
      <path d="M24 44V22" />
      <path d="M24 30c-8 0-13-5-13-13 8 0 13 5 13 13z" fill={c} fillOpacity={0.25} />
      <path d="M24 24c0-9 6-15 15-15 0 9-6 15-15 15z" fill={c} fillOpacity={0.25} />
    </S>
  ),
};


/** The spell glyph snapped to a pixel grid (voxel-style sprite). */
export function SpellIcon({ id, color }: { id: string; color: string }) {
  return (
    <PixelIcon id={id} color={color}>
      {SPELL_ICONS[id](color)}
    </PixelIcon>
  );
}
