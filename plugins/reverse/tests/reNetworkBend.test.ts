// SPDX-License-Identifier: AGPL-3.0-only
// A patch's tightest bend and the scan's beside it (networkBend): the
// principal curvature agrees with networkSpline's normalCurvature, an
// implementation of its own, in size and direction; and a quadric over the
// points near a spot gives a cylinder's radius back through the scan's
// noise, signed by the side it bends to, flat along its axis.
import { describe, expect, it } from 'vitest'
import type { Vec3 } from '../../../src/core/types'
import { FLAT_RADIUS, principalAt, scanBendAt } from '../core/networkBend'
import { normalCurvature, type PatchNet } from '../core/networkSpline'

describe('a patch’s principal bend', () => {
  it('is the largest normal curvature over every tangent direction, and lies along its direction', () => {
    const nu = 4
    const nv = 5
    const poles: number[] = []
    for (let i = 0; i < nu + 3; i++) {
      for (let j = 0; j < nv + 3; j++) {
        const x = i * 5
        const y = j * 4
        poles.push(x, y, 0.03 * x * x - 0.02 * x * y + 0.05 * y * y + Math.sin(i * j) * 0.5)
      }
    }
    const net: PatchNet = { nu, nv, poles: Float64Array.from(poles) }
    for (const [u, v] of [
      [0.3, 0.4],
      [0.7, 0.2],
      [0.5, 0.5],
    ]) {
      const r = principalAt(net, u, v)!
      expect(normalCurvature(net, u, v, r.dir, r.n)).toBeCloseTo(r.k, 9)
      const b: Vec3 = [r.n[1] * r.dir[2] - r.n[2] * r.dir[1], r.n[2] * r.dir[0] - r.n[0] * r.dir[2], r.n[0] * r.dir[1] - r.n[1] * r.dir[0]]
      let most = 0
      for (let a = 0; a < 180; a += 2) {
        const t = (a * Math.PI) / 180
        const w: Vec3 = [Math.cos(t) * r.dir[0] + Math.sin(t) * b[0], Math.cos(t) * r.dir[1] + Math.sin(t) * b[1], Math.cos(t) * r.dir[2] + Math.sin(t) * b[2]]
        most = Math.max(most, Math.abs(normalCurvature(net, u, v, w, r.n)))
      }
      expect(Math.abs(r.k)).toBeGreaterThanOrEqual(most - 1e-9)
    }
  })
})

describe('the scan’s bend beside a patch', () => {
  /** Points on a cylinder of radius r about the y axis, its top at z = r,
   *  with a little noise along the radius. */
  const cylinder = (r: number, noise: number) => {
    const out: number[] = []
    let s = 7
    const rand = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1
    for (let i = -40; i <= 40; i++) {
      for (let j = -40; j <= 40; j++) {
        const a = (i * 0.1) / r
        const rr = r + noise * rand()
        out.push(rr * Math.sin(a), j * 0.1, rr * Math.cos(a))
      }
    }
    return Float64Array.from(out)
  }

  it('reads a cylinder’s radius across its axis, signed by the side it bends to, and flat along it', () => {
    const cloud = [cylinder(3, 0.02)]
    const at: Vec3 = [0, 0, 3]
    // Bending towards −z (the axis), across the axis: R3.
    const across = scanBendAt(cloud, at, [0, 0, -1], [1, 0, 0], 1.5)!
    expect(1 / across.k).toBeGreaterThan(2.8)
    expect(1 / across.k).toBeLessThan(3.2)
    expect(across.points).toBeGreaterThan(500)
    // Asked with the normal the other way it reads negative.
    expect(1 / scanBendAt(cloud, at, [0, 0, 1], [1, 0, 0], 1.5)!.k).toBeLessThan(-2.8)
    // Along the axis it is flat.
    expect(Math.abs(scanBendAt(cloud, at, [0, 0, -1], [0, 1, 0], 1.5)!.k)).toBeLessThan(1 / 50)
    expect(FLAT_RADIUS).toBeGreaterThan(1000)
  })

  it('answers null with too few points near', () => {
    expect(scanBendAt([Float64Array.from([0, 0, 0, 1, 0, 0])], [0, 0, 0], [0, 0, 1], [1, 0, 0], 2)).toBeNull()
  })
})
