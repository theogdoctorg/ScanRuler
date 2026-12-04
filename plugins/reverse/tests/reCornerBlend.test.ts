// SPDX-License-Identifier: AGPL-3.0-only
// The routes to a convex corner where three blends meet (surfacingFixtures
// F3): a cube's corner whose three edges are rounded R3 into a ball, its
// skin scanned at a moulding's noise, the wall 2 mm. Each route is measured
// against the scan and against the corner's exact volume.
// - The skin a Patch network — a cell on each face, a strip on each round,
//   the ball either one three-sided cell split from its centre or drawn as
//   three four-sided cells with each strip halved to meet them. Both sit on
//   the scan at its noise; split from its centre, the spokes end on the
//   strips' sides as T-nodes, 7–30° off tangent and up to 0.04 mm apart
//   across the R3 arcs; drawn as quads, every curve is tangent and shared
//   exactly. Neither thickens, either way: the patches pinch where they
//   meet at the nodes — the fit holds tangency there by weight only — and
//   bend at R0.2–0.4 there, so no wall thicker than that comes off them.
//   Recorded, not asserted, as the F4 sharp-corner thicken is.
// - The sharp corner a block and its three edges rounded by one fillet:
//   exact, where the corner is a constant radius.
// - An oversize block split by the network's skin, the corner kept: no
//   offset, so the pinches do not matter — the corner on the scan at its
//   noise, its volume exact; drawn as quads it reads back from STEP as it
//   is, split from its centre 0.014 mm off (its T-nodes' gaps).

import { describe, expect, it } from 'vitest'
import { NominalSurface } from '../../../src/core/deviation/surface'
import { Builder } from '../core/build'
import type { Feature, ThickenSide } from '../core/features'
import { ReKernel } from '../core/kernel'
import { build, extrudeAll, rectangleSketch } from './reKit'
import { cornerBlend, cornerNetwork, cornerScan, deviation, SIGMA } from './surfacingFixtures'

const kernelPromise = ReKernel.load()
const KERNEL_TIMEOUT = 180_000
const WALL = 2
const fmt = (x: number) => Number(x.toPrecision(4))
const part = cornerBlend()
const { L, R } = part
const scan = cornerScan(part)
const inBlend = (i: number) => scan.blend[i] === 1
const said = (name: string, d: ReturnType<typeof deviation>) => `${name}: ${d.points} pts, within ±0.5 ${fmt(100 * d.within)} %, rms ${fmt(d.rms)} p95 ${fmt(d.p95)} max ${fmt(d.max)}`

async function builder() {
  const b = new Builder(await kernelPromise)
  b.setScan(new NominalSurface(scan.positions, scan.indices), scan.positions)
  return b
}

describe('surfacing: a corner where three blends meet (F3)', () => {
  for (const layout of ['split', 'quads'] as const) it(`a network over faces, rounds and the ball (${layout}), thickened 2 mm in`, async () => {
    const b = await builder()
    const net = cornerNetwork(1, part, layout)
    const sides: string[] = []
    const checks: (() => void)[] = []
    for (const side of ['in', 'out'] as ThickenSide[]) {
      const thicken: Feature = { id: 2, kind: 'thicken', name: 'Wall', sheet: 1, thickness: WALL, side, op: 'new', visible: true }
      const out = await build(b, [net, thicken])
      const r = out.results.find((x) => x.id === 1)!
      const n = r.network
      if (side === 'in') {
        const sheet = out.bodies.find((x) => x.id === 1)
        console.log([
          `network (${layout}): ${r.status}${r.message ? ` ${r.message}` : ''}; ${n?.patches.length} patches, rms ${n?.patches.map((p) => fmt(p.rms)).join(', ')}`,
          `  worst angle ${fmt(n?.worstAngle ?? NaN)}°, worst gap ${n?.worstGap?.toExponential(2)} mm; corners ${JSON.stringify(n?.corners.map((c) => [c.patches, fmt(c.angle)]))}`,
          sheet ? said('  scan against the sheet', deviation(sheet.mesh, scan, 0.5)) : '  no sheet',
          sheet ? said('  blend zone', deviation(sheet.mesh, scan, 0.5, inBlend)) : '',
        ].join('\n'))
        checks.push(() => {
          expect(r.status).toBe('ok')
          expect(deviation(sheet!.mesh, scan, 0.5).within).toBe(1)
          if (layout === 'quads') {
            expect(n!.patches.length).toBe(12)
            expect(n!.worstAngle).toBeLessThan(0.5)
            expect(n!.worstGap).toBeLessThan(1e-6)
          }
        })
      }
      const t = out.results.find((x) => x.id === 2)!
      const solid = out.bodies.find((x) => x.id === 2)
      // Inward is the side whose solid lies in the material, x, y, z ≤ 0.
      const inside = solid ? deviation(solid.mesh, { positions: Float32Array.of(-R - 1, -R - 1, -R - 1) }, 99).max : NaN
      sides.push(`thicken ${side}: ${t.status}${t.message ? ` — ${t.message.slice(0, 200)}` : ''}${solid ? `; closed ${solid.closed}, volume ${fmt(solid.volume)} (true ${fmt(part.volume() - part.volume(WALL))}), ball-centre to solid ${fmt(inside)}` : ''}`)
      if (solid?.closed && Math.abs(solid.volume / (part.volume() - part.volume(WALL)) - 1) < 0.01) {
        console.log(said(`  scan against the ${side} solid`, deviation(solid.mesh, scan, 0.5)))
        const check = b.verifyStep([2], b.exportStep([2]))
        sides.push(`  STEP: ${check.ok ? 'ok' : check.problems.join('; ')}`)
      }
    }
    console.log(sides.join('\n'))
    b.dispose()
    for (const check of checks) check()
  }, KERNEL_TIMEOUT)

  it('the sharp corner as a block, its three edges rounded R3 by one fillet', async () => {
    const b = await builder()
    const s = rectangleSketch(1, L, L, [-L, -L])
    const box = extrudeAll(2, s, -L, 0)
    const first = await build(b, [s, box])
    const blockVolume = first.bodies[0].volume
    const edges = first.bodies[0].topology.edges
      .map((e) => e.fingerprint)
      .filter((f) => f.mid.filter((x) => Math.abs(x) < 1e-6).length === 2)
    const out = await build(b, [s, box, { id: 3, kind: 'fillet', name: 'Corner', body: 2, edges, radius: R, chain: false, visible: true }])
    const r = out.results.find((x) => x.id === 3)!
    const body = out.bodies[0]
    console.log([
      `block ${fmt(blockVolume)} mm³ (true ${L ** 3}); ${edges.length} edges at the corner picked`,
      `fillet: ${r.status}${r.message ? ` ${r.message}` : ''}; volume ${fmt(body.volume)} (true ${fmt(part.volume())})`,
      said('  scan against the solid', deviation(body.mesh, scan, 0.5)),
      said('  blend zone', deviation(body.mesh, scan, 0.5, inBlend)),
    ].join('\n'))
    expect(edges.length).toBe(3)
    expect(r.status).toBe('ok')
    expect(body.volume / part.volume()).toBeCloseTo(1, 4)
    b.dispose()
  }, KERNEL_TIMEOUT)

  for (const layout of ['split', 'quads'] as const) it(`an oversize block split by the network’s skin (${layout}), the corner kept`, async () => {
    const b = await builder()
    // The block starts 2 mm inside the network's edge, so the skin cuts
    // clean through its sides, and stands 0.5 mm proud of the faces.
    const lo = -L + 2
    const s = rectangleSketch(3, 0.5 - lo, 0.5 - lo, [lo, lo])
    const block = extrudeAll(4, s, lo, 0.5)
    const split: Feature = { id: 5, kind: 'split', name: 'Skin', body: 4, tools: [1], keep: 'largest', tolerance: 3 * SIGMA, overlap: 0.5, visible: true }
    const out = await build(b, [cornerNetwork(1, part, layout), s, block, split])
    // The scan the block reaches: inside its sides by half a millimetre.
    const p = scan.positions
    const inBlock = (i: number) => p[i * 3] > lo + 0.5 && p[i * 3 + 1] > lo + 0.5 && p[i * 3 + 2] > lo + 0.5
    const r = out.results.find((x) => x.id === 5)!
    const body = out.bodies.find((x) => x.id === 4)
    const truth = part.volume(0, L - 2)
    console.log([
      `split (${layout}): ${r.status}${r.message ? ` ${r.message}` : ''}${r.warning ? ` (warning: ${r.warning})` : ''}`,
      body ? `  volume ${fmt(body.volume)} (true ${fmt(truth)}), closed ${body.closed}` : '  no body',
      body ? said('  scan inside the block against the solid', deviation(body.mesh, scan, 0.5, inBlock)) : '',
      body ? said('  blend zone', deviation(body.mesh, scan, 0.5, (i) => inBlend(i) && inBlock(i))) : '',
    ].join('\n'))
    const check = body ? b.verifyStep([4], b.exportStep([4])) : null
    console.log(`  STEP: ${check?.ok ? 'ok' : check?.problems.join('; ')}`)
    expect(r.status).toBe('ok')
    expect(body!.closed).toBe(true)
    expect(body!.volume / truth).toBeCloseTo(1, 2)
    expect(deviation(body!.mesh, scan, 0.5, inBlock).within).toBe(1)
    if (layout === 'quads') expect(check!.ok).toBe(true)
    b.dispose()
  }, KERNEL_TIMEOUT)
})
