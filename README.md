# VoxTastic

A fantasy voxel sandbox where every voxel is simulated, rendered with ray tracing and global illumination. It runs entirely on the GPU via **WebGPU** and is built with **Vite + React + TypeScript + Bun**.

Burn down a forest and watch the fire climb the trunks and leave charcoal and ash behind. Pour water and see it find its level. Drop sand into a pile that slides. Meet lava with water and get obsidian and a cloud of steam. Cut a tree trunk and the crown falls as real debris.

## Features

### Rendering
- **Hierarchical voxel ray tracing:** a brick occupancy grid (8³ bricks) feeds a per-voxel DDA. Every pixel is a real ray, not a rasterised mesh.
- **Global illumination with a world-space radiance cache:** each visible voxel face gathers cosine-weighted GI rays into a hashed per-face cache. Secondary hits read the cache, so light bounces build up over frames (infinite-bounce GI). Fire, lava, crystals and spells light the world.
- **Physically based sky:** Nishita single-scattering atmosphere, a sun disk, volumetric-looking clouds with cloud shadows, and a moon and stars at night. Time of day changes the light.
- **Water:** animated normals, Fresnel reflection, refraction, absorption and caustics. Glass and ice refract light, and polished materials give glossy reflections.
- **Volumetrics:** fire, smoke and steam are ray-marched participating media. Spells and projectiles cast coloured point and beam lights.
- **Post-processing:** temporal anti-aliasing with YCoCg variance clipping, physically based bloom (6 levels), auto exposure, AgX tonemapping, a sharpen pass and a vignette.
- **Dynamic resolution:** the render scale adapts to hold your frame rate.

### Simulation (all on the GPU)
- **Cellular automaton:** a Margolus 2×2×2 block automaton runs over *active bricks only*, so a quiet world costs almost nothing.
- **Granular materials:** sand, gravel, dirt, ash and snow fall and slide into piles.
- **Liquids:** water and lava flow, spread and settle, with energy damping so lakes go still.
- **Gases:** smoke and steam rise, drift and dissipate, and steam condenses back into water.
- **Fire:** fire spreads to flammable material, mostly upwards. Wood burns to charcoal and embers, leaves burn to ash, grass catches and flowers wilt.
- **Reactions:** lava + water → obsidian/basalt + steam, lava melts sand into glass, frost freezes water to ice, and fire melts snow and ice.
- **Structural integrity:** trees keep a support distance to the ground. Cut a trunk and everything above breaks off as falling debris.
- **Debris particles:** up to 262k particles fly ballistically. They live *inside* the voxel grid, so they are ray traced and lit like everything else. They bounce and come to rest as rubble.

### Gameplay
Ten spells (keys `1`–`0`, LMB to cast, RMB for the alternate cast):

| Key | Spell | LMB | RMB |
| --- | ----- | --- | --- |
| 1 | Fireball | exploding fireball that sets things alight | arcane bolt |
| 2 | Thunderstrike | lightning on the target (fuses sand into glass) | – |
| 3 | Meteor | a meteor from the sky | – |
| 4 | Disintegrate | hold: beam that shreds matter into debris | – |
| 5 | Telekinesis | hold: rip matter into a vortex, release to hurl it | drop gently |
| 6 | Tidecall | hold: water torrent | water orb |
| 7 | Earthshaper | hold: sand stream | stone pillar |
| 8 | Magma Surge | hold: lava stream | lava bomb |
| 9 | Frost Nova | frost orb (freezes water, quenches fire) | nova around you |
| 0 | Verdant Growth | seed that grows a tree | regrow the land around you |

Other controls: `WASD` move, `Space` jump/swim/rise, `Shift` sprint, `F` levitate, `Ctrl`/`Z` descend, `Q` blink, `C` Archmage mode (infinite mana), `[`/`]` change the time of day, `R` return to spawn, `F3` stats, `Esc` grimoire (settings, spell list).

All sound is synthesized live with WebAudio. The game ships no audio files.

## Running

```bash
bun install
bun run dev      # http://localhost:5173
bun run build    # type-check + production build into dist/
bun run preview
```

You need a browser with WebGPU: a current Chrome or Edge, Safari on macOS 26 or later, or Firefox with WebGPU enabled. A discrete GPU is recommended for the larger worlds and the *High*/*Ultra* presets.

Testing aids (URL parameters):

- `?autostart&size=small&quality=low` skips the menu; `&seed=N` picks the world.
- `&nolock` runs without pointer lock.
- `&time=18.5`, `&scale=0.5` and `&s_<setting>=<value>` (e.g. `s_timeSpeed=0`) override settings.
- `&cam=x,y,z,yaw,pitch` places a levitating camera.
- `&dbg=1..5` shows a lighting debug view: direct, indirect, albedo, sun visibility, GI cache.
- `&offscreen` renders to a texture rather than the canvas (for headless capture via `__engine.captureFrame()`); `&noauto` freezes dynamic resolution.
- F3 toggles the stats overlay.

## World sizes

| Preset | Voxels | Voxel memory |
| ------ | ------ | ------------ |
| Islet | 256 × 128 × 256 | 32 MB |
| Isle | 512 × 128 × 512 | 128 MB |
| Archipelago | 768 × 128 × 768 | 288 MB |
| Realm | 1024 × 128 × 1024 | 512 MB |

## Architecture

```
src/
  engine/
    Engine.ts      frame loop, readbacks, spell → GPU plumbing, dynamic resolution
    World.ts       voxel/brick/particle buffers, worldgen + simulation passes
    Renderer.ts    ray tracing, GI cache, TAA, bloom, exposure, composite
    Player.ts      first-person physics against a 64³ occupancy readback
    Spells.ts      spell book
    Audio.ts       procedural sound
    sky.ts         CPU sun/moon/ambient model matching the shader atmosphere
    materials.ts   material table (physics + optics), uploaded as a uniform
    shaders/
      common.wgsl  voxel layout, frame uniforms, hashes
      trace.wgsl   brick + voxel DDA with volumetric media
      render.wgsl  primary shading, reflections/refraction, GI cache
      post.wgsl    TAA, bloom, exposure, composite, sky LUT
      worldgen.wgsl / trees.wgsl   island generator
      sim.wgsl     active-brick scheduling, Margolus CA, structural support
      particles.wgsl  debris particles and conjured streams
      edits.wgsl   explosions, fills, freezing, ripping, lightning, growth
      projectiles.wgsl  spell projectiles, beams, lights, impact events
  ui/              React HUD, menus and SVG spell icons
```

Voxels are 32-bit words: 8 bits of material, 8 bits of per-material state (fire life, liquid energy, burn timer), 8 bits of colour variation, 7 bits of structural support and 1 bit that marks a cell owned by a flying particle. Storage is brick-major, so a brick's 512 voxels are contiguous in memory. That keeps ray traversal and simulation cache-friendly.
