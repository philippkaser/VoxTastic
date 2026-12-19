// Voxel scale: how many voxels make up one 25 cm "unit".
// Gameplay distances, speeds and radii are written in units and multiplied by VS,
// so changing the voxel size keeps the world, the player and every spell the same physical size.
export let VS = 2;

export function setVoxelScale(v: number) {
  VS = v;
}

/** Units -> voxels. */
export const u = (x: number) => x * VS;
