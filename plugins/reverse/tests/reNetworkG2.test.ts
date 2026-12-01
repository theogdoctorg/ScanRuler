// SPDX-License-Identifier: AGPL-3.0-only
// A patch network's curves held curvature-continuous (G2). On the synthetic
// floor-to-wall blend (surfacingFixtures F1) — a blend that is itself G2 to
// the floor and the wall, widening 4 → 8 mm — a network with a cell on the
// blend and its two edge curves held only tangent meets the floor and the
// wall with a jump in curvature of about R7 (the baseline), and the patch
// next to it bends the other way; held G2, the jump goes, read by the fit
// and by a measure of the patches of its own, the tangency stays, and the
// patches sit on the scan as before. Made a body, each face is its patch's
// own surface, so what was held reaches the kernel's faces and STEP. A G2
// curve whose patch has too few spans across it is held tangent only, and
// says so. On F2's corner — a true arc, tangent only to the wall and the lip
// — G2 is the wrong thing to ask, and the fit says what it costs.

import { describe, expect, it } from 'vitest'
import { NominalSurface } from '../../../src/core/deviation/surface'
import { ScanPaths } from '../../../src/core/geometry/scanPath'
import { Builder } from '../core/build'
import type { NetworkFeature } from '../core/features'
import { ReKernel } from '../core/kernel'
import { readNetwork } from '../core/network'
import { build } from './reKit'
import { blendFloorWall, curvatureAcross, deviation, scanOf, stripNetwork, twistingWall } from './surfacingFixtures'

const kernelPromise = ReKernel.load()
const fmt = (x: number) => Number(x.toPrecision(3))

describe('patch network held G2', () => {
  const part = blendFloorWall()
  const scan = scanOf(part)
  const paths = new ScanPaths(scan.positions, scan.indices)
  // Curves along the part: 1 the floor's rim, 2 and 3 the blend's edges, 4
  // the wall's top.
  const network = (g2: number[], spans: Record<string, number> = {}): NetworkFeature => ({ ...stripNetwork(1, part, [0, 'blendStart', 'blendEnd', 1], 6, [], g2), spans })
  const blendEdges = (fit: NonNullable<ReturnType<typeof readNetwork>['fit']>) => fit.shared.filter((s) => s.curve === 2 || s.curve === 3)

  it('takes the jump in curvature out across the blend’s edges, the tangency and the fit kept', () => {
    const g1 = readNetwork(paths, network([])).fit!
    const g2 = readNetwork(paths, network([1, 2])).fit!
    const own = (fit: typeof g1) => blendEdges(fit).map((s) => `curve ${s.curve}: angle ${fmt(s.angle)}°, jump ${fmt(s.jump!)} /mm (${fmt(100 * s.jumpShare!)} %)${s.g2 !== undefined ? `, g2 ${s.g2}` : ''}`)
    const measured = (fit: typeof g1) => curvatureAcross(fit).filter((c) => c.curve === 2 || c.curve === 3)
    const rms = (fit: typeof g1) => Math.sqrt(fit.patches.reduce((s, p) => s + p.rms * p.rms * p.points, 0) / fit.patches.reduce((s, p) => s + p.points, 0))
    console.log([`G1: rms ${fmt(rms(g1))}`, ...own(g1), ...measured(g1).map((c) => `  measured: curve ${c.curve} jump ${fmt(c.jump)} /mm`), `G2: rms ${fmt(rms(g2))}`, ...own(g2), ...measured(g2).map((c) => `  measured: curve ${c.curve} jump ${fmt(c.jump)} /mm`)].join('\n'))
    // Tangent only: the baseline's jump, about R7 at the blend's edge where
    // the truth has none.
    for (const s of blendEdges(g1)) expect(s.jump!).toBeGreaterThan(0.05)
    for (const s of blendEdges(g2)) {
      expect(s.g2).toBe(true)
      expect(s.angle).toBeLessThan(0.5)
      expect(s.jumpShare!).toBeLessThan(0.1)
    }
    // Measured apart from the fit's own reading, on the same patches.
    for (const c of measured(g2)) expect(c.jump).toBeLessThan(0.1 * Math.max(...measured(g1).map((x) => x.jump)))
    // The patches on the scan as before, near enough.
    expect(rms(g2)).toBeLessThan(1.1 * rms(g1))
    // Curves not asked are not reported held.
    expect(g2.shared.find((s) => s.curve === 1)).toBeUndefined()
  })

  it('holds a G2 curve tangent only where a patch has too few spans across it, and says so', () => {
    // Curve 5 runs across the floor at the part's start: two spans across
    // the floor's patch, too few for its second row of poles to be its own.
    const fit = readNetwork(paths, network([1, 2], { '5': 2 })).fit!
    const [floorEdge, wallEdge] = blendEdges(fit).sort((a, b) => a.curve - b.curve)
    expect(floorEdge.g2).toBe(false)
    expect(floorEdge.angle).toBeLessThan(0.5)
    expect(wallEdge.g2).toBe(true)
  })

  it('reaches the kernel’s faces: built, the body sits on the scan as fitted and reads back from STEP', async () => {
    const b = new Builder(await kernelPromise)
    b.setScan(new NominalSurface(scan.positions, scan.indices), scan.positions)
    const out = await build(b, [network([1, 2])])
    expect(out.results.map((r) => `${r.id} ${r.status}${r.message ? `: ${r.message}` : ''}`)).toEqual(['1 ok'])
    const report = out.results[0].network!
    for (const c of report.curves.filter((x) => x.curve === 2 || x.curve === 3)) {
      expect(c.g2).toBe(true)
      expect(c.jumpShare!).toBeLessThan(0.1)
      expect(c.gap).toBeLessThan(1e-6)
    }
    const body = out.bodies.find((x) => x.id === 1)!
    expect(deviation(body.mesh, scan, 0.5).within).toBe(1)
    const check = b.verifyStep([1], b.exportStep([1]))
    expect(check.ok).toBe(true)
    b.dispose()
  })

  it('says what G2 costs where the truth is an arc, tangent only', () => {
    const wall = twistingWall()
    const s = scanOf(wall)
    const p = new ScanPaths(s.positions, s.indices)
    const f = (g2: number[]) => stripNetwork(1, wall, [0, 'cornerStart', 'cornerEnd', 1], 6, [], g2)
    const rmsOf = (fit: NonNullable<ReturnType<typeof readNetwork>['fit']>) => fit.patches.map((x) => fmt(x.rms)).join(', ')
    const g1 = readNetwork(p, f([])).fit!
    const g2 = readNetwork(p, f([1, 2])).fit!
    console.log(`F2 corner (a true arc): G1 patches rms ${rmsOf(g1)}; G2 ${rmsOf(g2)}`)
    // The corner's patch, made to start and end with the wall's and the
    // lip's curvature — none — cannot be the arc between: well off the
    // scan's noise, where held tangent only it sits on it.
    expect(g1.patches[1].rms).toBeLessThan(0.06)
    expect(g2.patches[1].rms).toBeGreaterThan(2 * g1.patches[1].rms)
    wall.release()
  })
})
