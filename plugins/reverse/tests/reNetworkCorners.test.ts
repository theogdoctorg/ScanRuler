// SPDX-License-Identifier: AGPL-3.0-only
// A cell's corners placed on its boundary loop (networkMap.ts
// cornersOnLoop): each at its nearest vertex where those come round in
// order — the place every cell that maps took before; where they do not,
// as a cell a scan edge or two wide gives, its two corners at one end
// nearest the same vertex, in order round the loop at the least distance;
// and where the loop never comes near a corner — two sides run together
// before it — said so, by how far.
import { describe, expect, it } from 'vitest'
import type { Vec3 } from '../../../src/core/types'
import { cornersOnLoop } from '../core/networkMap'

/** A loop of points, as positions and the loop's indices into them. */
function loopOf(points: [number, number][]): { positions: Float64Array; loop: number[] } {
  return { positions: Float64Array.from(points.flatMap(([x, y]) => [x, y, 0])), loop: points.map((_, i) => i) }
}

/** A thin strip's loop, counter-clockwise: the bottom from (0, 0) to
 *  (9, 0), one vertex at the right end half-way up, the top back to (0, 1). */
const strip = (): [number, number][] => [...Array.from({ length: 10 }, (_, i) => [i, 0] as [number, number]), [10, 0.45], ...Array.from({ length: 10 }, (_, i) => [9 - i, 1] as [number, number])]

describe('a cell’s corners on its boundary', () => {
  it('takes each corner’s nearest vertex where they come in order', () => {
    const { positions, loop } = loopOf([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10], [5, 10], [0, 10], [0, 5]])
    const corners: Vec3[] = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]]
    expect(cornersOnLoop(positions, loop, corners)).toEqual([0, 2, 4, 6])
  })

  it('places two corners nearest one vertex in order round the loop, each near its own', () => {
    const { positions, loop } = loopOf(strip())
    const corners: Vec3[] = [[0, 0, 0], [10, 0, 0], [10, 1, 0], [0, 1, 0]]
    // Nearest first, both right-hand corners take the one vertex there.
    const at = cornersOnLoop(positions, loop, corners)
    expect(Array.isArray(at)).toBe(true)
    const placed = at as number[]
    for (let k = 1; k < placed.length; k++) expect(placed[k]).toBeGreaterThan(placed[k - 1])
    const p = (i: number): Vec3 => [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]]
    placed.forEach((i, k) => expect(Math.hypot(p(i)[0] - corners[k][0], p(i)[1] - corners[k][1])).toBeLessThan(1.2))
    expect(placed[0]).toBe(0)
    expect(placed[3]).toBe(20)
  })

  it('says a corner the loop never comes near is beyond where its sides run together', () => {
    const { positions, loop } = loopOf(strip())
    // The strip's own corners but its far end 20 along: the loop stops at 10.
    const corners: Vec3[] = [[0, 0, 0], [20, 0, 0], [20, 1, 0], [0, 1, 0]]
    const said = cornersOnLoop(positions, loop, corners)
    expect(said).toMatch(/does not reach its corner at \(20\.0, 0\.0, 0\.0\) — the nearest of it is 10\.\d+ mm off/)
  })
})
