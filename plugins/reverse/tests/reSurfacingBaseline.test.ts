// SPDX-License-Identifier: AGPL-3.0-only
// Where the surface route stands on the synthetic surfacing parts
// (surfacingFixtures.ts), measured before anything is added to it: each
// part built the ways the workspace can build it today, and the scan read
// against the result. What it locks: each route builds, the trough closes
// into one valid solid with no fuzzy step and reads back from STEP. What it
// reports, for the work that follows (G2 continuity, the scan-fitted
// blend): the share of the scan within ±T, its RMS and 95th percentile,
// in the blend zones alone too, and the curvature jump across every curve
// the network holds tangent. The numbers are logged, not held: they are
// the baseline the later tests are held against.

import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { NominalSurface } from '../../../src/core/deviation/surface'
import { ScanPaths } from '../../../src/core/geometry/scanPath'
import type { Vec3 } from '../../../src/core/types'
import { Builder } from '../core/build'
import type { Feature, NetworkFeature, ThickenSide } from '../core/features'
import { ReKernel } from '../core/kernel'
import { readNetwork } from '../core/network'
import { patchPoint } from '../core/networkSpline'
import { build } from './reKit'
import { blendFloorWall, curvatureAcross, deviation, meshOf, ruledThrough, scanOf, SIGMA, stripNetwork, type SweptPart, trough, twistingWall } from './surfacingFixtures'

const kernelPromise = ReKernel.load()
/** The session's tolerance, and a tight one at three sigmas of the noise. */
const T = 0.5
const TIGHT = Number((3 * SIGMA).toFixed(3))
/** The trough's builds thicken a 55 k-point scan's skin, several times
 *  over: some 25 s alone, a minute beside the rest of the suite. */
const KERNEL_TIMEOUT = 180_000

type Scan = ReturnType<typeof scanOf>

async function builderOn(scan: Scan) {
  const b = new Builder(await kernelPromise)
  b.setScan(new NominalSurface(scan.positions, scan.indices), scan.positions)
  return b
}

const fmt = (x: number, d = 3) => Number(x.toPrecision(d))
function line(name: string, d: ReturnType<typeof deviation>) {
  return `${name}: ${d.points} pts, within ±${T} ${fmt(100 * d.within, 4)} %, rms ${fmt(d.rms)} p95 ${fmt(d.p95)} max ${fmt(d.max)}`
}
const both = (mesh: Parameters<typeof deviation>[0], scan: Scan, only?: (i: number) => boolean) => ({ loose: deviation(mesh, scan, T, only), tight: deviation(mesh, scan, TIGHT, only) })

/** The scan's vertices in a band of u that moves along v. */
const zone = (scan: Scan, lo: (v: number) => number, hi: (v: number) => number) => (i: number) => scan.u[i] >= lo(scan.v[i]) && scan.u[i] <= hi(scan.v[i])

/** The scan's vertex indices whose u passes the test: a surface's region. */
const region = (scan: Scan, keep: (u: number, v: number) => boolean) => Uint32Array.from(Array.from({ length: scan.vertices }, (_, i) => i).filter((i) => keep(scan.u[i], scan.v[i])))

const surfaceFeature = (id: number, name: string, r: Uint32Array): Feature => ({ id, kind: 'surface', name, region: r, fit: { net: null, degree: 3, expandPct: 40, smoothness: 0.01, robust: true }, visible: true })
const split = (id: number, body: number, tools: number[]): Feature => ({ id, kind: 'split', name: `Trim ${id}`, body, tools, keep: 'scan', tolerance: 0.3, overlap: 0.5, visible: true })

function curvatureLines(f: NetworkFeature, scan: Scan) {
  const r = readNetwork(new ScanPaths(scan.positions, scan.indices), f)
  const across = curvatureAcross(r.fit!)
  return across.map((c) => `curve ${c.curve}${c.crease ? ' (crease)' : ''}: angle ${fmt(c.angle)}°, curvature jump ${fmt(c.jump)} /mm (${fmt(100 * c.relative)} %) at [${c.at.map((x) => fmt(x, 4)).join(', ')}]`)
}

function said(out: Awaited<ReturnType<typeof build>>) {
  return out.results.map((r) => `${r.id} ${r.status}${r.message ? `: ${r.message}` : ''}`)
}

/** No step of the build played its booleans again fuzzy. */
function noFuzzy(out: Awaited<ReturnType<typeof build>>) {
  for (const r of out.results) for (const text of [r.message, r.warning, r.note]) expect(text ?? '').not.toMatch(/fuzz/i)
}

describe('surfacing baseline: F1 floor-to-wall blend', () => {
  const part = blendFloorWall()
  let scan: Scan
  beforeAll(() => void (scan = scanOf(part)))
  afterAll(() => part.release())
  const blend = (i: number) => zone(scan, (v) => part.mark('blendStart', v), (v) => part.mark('blendEnd', v))(i)

  it('a network with a cell on the blend, its curves on the blend’s true edges', async () => {
    const b = await builderOn(scan)
    const f = stripOf(part, ['blendStart', 'blendEnd'])
    const t0 = performance.now()
    const out = await build(b, [f])
    const ms = performance.now() - t0
    expect(said(out)).toEqual(['1 ok'])
    const r = out.results[0].network!
    const mesh = out.bodies.find((x) => x.id === 1)!.mesh
    const all = both(mesh, scan)
    const z = both(mesh, scan, blend)
    console.log(
      [
        `F1-A network floor | blend | wall (curves on the blend's true edges), built in ${fmt(ms / 1000)} s`,
        line('  all', all.loose),
        line(`  all (±${TIGHT})`, all.tight).replace(`within ±${T}`, `within ±${TIGHT}`),
        line('  blend zone', z.loose),
        line(`  blend zone (±${TIGHT})`, z.tight).replace(`within ±${T}`, `within ±${TIGHT}`),
        `  patches rms ${r.patches.map((p) => fmt(p.rms)).join(', ')}; worst angle ${fmt(r.worstAngle)}°, worst gap ${fmt(r.worstGap)} mm; spans ${r.strips.map((s) => s.spans).join(', ')}`,
        ...curvatureLines(f, scan).map((x) => `  ${x}`),
      ].join('\n'),
    )
    expect(r.worstAngle).toBeLessThan(0.5)
    b.dispose()
  })

  it('a network with no cell on the blend: floor | blend and wall together', async () => {
    const b = await builderOn(scan)
    const f = stripOf(part, ['blendStart'])
    const out = await build(b, [f])
    expect(said(out)).toEqual(['1 ok'])
    const mesh = out.bodies.find((x) => x.id === 1)!.mesh
    const all = both(mesh, scan)
    const z = both(mesh, scan, blend)
    console.log([`F1-B network floor | blend+wall`, line('  all', all.loose), line('  blend zone', z.loose), line(`  blend zone (±${TIGHT})`, z.tight).replace(`within ±${T}`, `within ±${TIGHT}`), ...curvatureLines(f, scan).map((x) => `  ${x}`)].join('\n'))
    b.dispose()
  })

  it('two fitted surfaces trimmed to each other and joined: a sharp corner where the blend was', async () => {
    const b = await builderOn(scan)
    const floor = region(scan, (u, v) => u < part.mark('blendStart', v))
    const wall = region(scan, (u, v) => u > part.mark('blendEnd', v))
    const out = await build(b, [surfaceFeature(1, 'Floor', floor), surfaceFeature(2, 'Wall', wall), split(3, 2, [1]), split(4, 1, [2]), { id: 5, kind: 'boolean', name: 'Skin', op: 'join', body: 1, tool: 2, visible: true }])
    expect(said(out)).toEqual(['1 ok', '2 ok', '3 ok', '4 ok', '5 ok'])
    const mesh = out.bodies.find((x) => x.id === 1)!.mesh
    const all = both(mesh, scan)
    const z = both(mesh, scan, blend)
    const off = both(mesh, scan, (i) => !blend(i))
    console.log([`F1-C surfaces floor + wall, split and joined (no blend)`, line('  all', all.loose), line('  off the blend', off.loose), line('  blend zone', z.loose)].join('\n'))
    b.dispose()
  })
})

describe('surfacing baseline: F2 twisting wall', () => {
  const part = twistingWall()
  let scan: Scan
  beforeAll(() => void (scan = scanOf(part)))
  afterAll(() => part.release())
  const corner = (i: number) => zone(scan, (v) => part.mark('cornerStart', v), (v) => part.mark('cornerEnd', v))(i)

  it('a network wall | corner | lip, tangent across both', async () => {
    const b = await builderOn(scan)
    const f = stripOf(part, ['cornerStart', 'cornerEnd'])
    const t0 = performance.now()
    const out = await build(b, [f])
    const ms = performance.now() - t0
    expect(said(out)).toEqual(['1 ok'])
    const r = out.results[0].network!
    const mesh = out.bodies.find((x) => x.id === 1)!.mesh
    const all = both(mesh, scan)
    const c = both(mesh, scan, corner)
    const lean = leanAtEnds(f, scan, part)
    console.log(
      [
        `F2-A network wall | corner | lip, built in ${fmt(ms / 1000)} s`,
        line('  all', all.loose),
        line(`  all (±${TIGHT})`, all.tight).replace(`within ±${T}`, `within ±${TIGHT}`),
        line('  corner zone', c.loose),
        ...lean.map((l) => `  lean at y ${fmt(l.y)}, ${l.where}: fitted ${fmt(l.fitted)}°, true ${fmt(l.truth)}° (${fmt(l.fitted - l.truth, 2)}°)`),
        `  patches rms ${r.patches.map((p) => fmt(p.rms)).join(', ')}; worst angle ${fmt(r.worstAngle)}°; spans ${r.strips.map((s) => s.spans).join(', ')}`,
        ...curvatureLines(f, scan).map((x) => `  ${x}`),
      ].join('\n'),
    )
    b.dispose()
  })

  it('one patch over wall, corner and lip', async () => {
    const b = await builderOn(scan)
    const f = stripOf(part, [])
    const out = await build(b, [f])
    expect(said(out)).toEqual(['1 ok'])
    const mesh = out.bodies.find((x) => x.id === 1)!.mesh
    console.log([`F2-B network, one patch`, line('  all', both(mesh, scan).loose), line('  corner zone', both(mesh, scan, corner).loose)].join('\n'))
    b.dispose()
  })

  it('a ruled loft through exact stations, the best a ruled loft can do', () => {
    const lines: string[] = []
    for (const stations of [5, 9]) {
      const across = Math.ceil(part.profile(0).length / 0.1)
      const mesh = meshOf(ruledThrough(part, stations), across, (stations - 1) * 4)
      lines.push(line(`  ${stations} stations, all`, both(mesh, scan).loose), line(`  ${stations} stations, all (±${TIGHT})`, both(mesh, scan).tight).replace(`within ±${T}`, `within ±${TIGHT}`))
    }
    console.log([`F2-C ruled loft through exact stations (no kernel; a lower bound on its error)`, ...lines].join('\n'))
  })
})

describe('surfacing baseline: F4 trough, skinned, joined and thickened', () => {
  const part = trough()
  let scan: Scan
  beforeAll(() => void (scan = scanOf(part)))
  afterAll(() => part.release())
  const blends = (i: number) => zone(scan, (v) => part.mark('leftStart', v), (v) => part.mark('leftEnd', v))(i) || zone(scan, (v) => part.mark('rightStart', v), (v) => part.mark('rightEnd', v))(i)
  const WALL = 1.8
  const expected = bandVolume(part, WALL)

  it('one network over walls, blends and floor, thickened 1.8 mm into the trough', async () => {
    const b = await builderOn(scan)
    const f = stripOf(part, ['leftStart', 'leftEnd', 'rightStart', 'rightEnd'])
    const { out, side } = await thickenInto(b, [f], 1, WALL)
    const solid = out.bodies.find((x) => x.id === 9)!
    const check = b.check(9, 0.01, undefined, true)!
    const text = b.exportStep([9])
    const step = b.verifyStep([9], text)
    const r = out.results[0].network!
    console.log(
      [
        `F4-A network, 5 cells, thickened ${WALL} ${side}`,
        `  solid: closed ${solid.closed}, valid ${check.valid}, solids ${check.solids}, volume ${fmt(solid.volume, 6)} mm³ against ${fmt(expected, 6)} (${fmt((100 * (solid.volume - expected)) / expected)} %)`,
        `  STEP read-back ok ${step.ok}${step.problems.length ? `: ${step.problems.join('; ')}` : ''}`,
        line('  scan against the solid', both(solid.mesh, scan).loose),
        line('  blend zones', both(solid.mesh, scan, blends).loose),
        `  worst angle ${fmt(r.worstAngle)}°; spans ${r.strips.map((s) => s.spans).join(', ')}`,
        ...curvatureLines(f, scan).map((x) => `  ${x}`),
      ].join('\n'),
    )
    expect(solid.closed).toBe(true)
    expect(check.valid).toBe(true)
    expect(check.solids).toBe(1)
    expect(step.ok).toBe(true)
    noFuzzy(out)
    b.dispose()
  }, KERNEL_TIMEOUT)

  it('three fitted surfaces trimmed to each other, joined and thickened: sharp corners', async () => {
    const b = await builderOn(scan)
    const left = region(scan, (u, v) => u < part.mark('leftStart', v))
    const floor = region(scan, (u, v) => u > part.mark('leftEnd', v) && u < part.mark('rightStart', v))
    const right = region(scan, (u, v) => u > part.mark('rightEnd', v))
    const skins: Feature[] = [
      surfaceFeature(1, 'Left wall', left),
      surfaceFeature(2, 'Floor', floor),
      surfaceFeature(3, 'Right wall', right),
      split(4, 1, [2]),
      split(5, 3, [2]),
      split(6, 2, [1, 3]),
      { id: 7, kind: 'boolean', name: 'Skin', op: 'join', body: 2, tool: [1, 3], visible: true },
    ]
    const joined = await build(b, skins)
    expect(said(joined).every((s) => / ok$/.test(s)), said(joined).join('\n')).toBe(true)
    noFuzzy(joined)
    const skin = joined.bodies.find((x) => x.id === 2)!
    const lines = [`F4-B surfaces walls + floor, split, joined, thickened ${WALL}`, line('  scan against the joined skin', both(skin.mesh, scan).loose), line('  blend zones', both(skin.mesh, scan, blends).loose)]
    // Today a sharp-cornered skin thickens on one side only: the side that
    // must intersect its offset faces at the corners comes back with no
    // solid. Each side's outcome is recorded; the trough's side is the one
    // above the floor.
    for (const side of ['in', 'out'] as ThickenSide[]) {
      const out = await build(b, [...skins, { id: 9, kind: 'thicken', name: 'Wall', sheet: 2, thickness: WALL, side, op: 'new', visible: true }])
      const r = out.results.find((x) => x.id === 9)!
      const solid = out.bodies.find((x) => x.id === 9)
      if (r.status !== 'ok' || !solid) {
        lines.push(`  ${side}: failed — ${r.message}`)
        continue
      }
      const check = b.check(9, 0.01, undefined, true)!
      const into = solid.box!.min[2] > -0.1
      lines.push(`  ${side} (${into ? 'into the trough' : 'outside it'}): closed ${solid.closed}, valid ${check.valid}, solids ${check.solids}, volume ${fmt(solid.volume, 6)} mm³ against ${fmt(expected, 6)} with blends (${fmt((100 * (solid.volume - expected)) / expected)} %)`)
      noFuzzy(out)
    }
    console.log(lines.join('\n'))
    b.dispose()
  }, KERNEL_TIMEOUT)
})

/** A strip network across the part at the marks given, between its rims. */
function stripOf(part: SweptPart, marks: string[]): NetworkFeature {
  return stripNetwork(1, part, [0, ...marks, 1])
}

/** The skin `sheet` thickened as feature 9, on the side that puts the wall
 *  into the trough — above the floor — whichever way the sheet's normal
 *  happens to face. */
async function thickenInto(b: Builder, features: Feature[], sheet: number, thickness: number) {
  for (const side of ['in', 'out'] as ThickenSide[]) {
    const out = await build(b, [...features, { id: 9, kind: 'thicken', name: 'Wall', sheet, thickness, side, op: 'new', visible: true }])
    const solid = out.bodies.find((x) => x.id === 9)
    if (solid && solid.box!.min[2] > -0.1) return { out, side }
  }
  throw new Error('neither side of the skin thickens into the trough')
}

/** The wall's volume as the definition has it: the profile's band of
 *  `thickness` on the trough's side (left of the profile as it runs), its
 *  area by the shoelace, averaged along the part — the setback, and with it
 *  the area, changes along it — times the length. */
function bandVolume(part: SweptPart, thickness: number): number {
  const samples = 21
  let sum = 0
  for (let k = 0; k < samples; k++) {
    const m = part.profile((k / (samples - 1)) * part.length)
    const pts = Array.from({ length: m.s.length }, (_, i): [number, number] => [m.xz[i * 2], m.xz[i * 2 + 1]])
    const off: [number, number][] = pts.map((p, i) => {
      const a = pts[Math.max(0, i - 1)]
      const b = pts[Math.min(pts.length - 1, i + 1)]
      const dx = b[0] - a[0], dz = b[1] - a[1]
      const l = Math.hypot(dx, dz) || 1
      return [p[0] - (dz / l) * thickness, p[1] + (dx / l) * thickness]
    })
    const ring = [...pts, ...off.reverse()]
    let area = 0
    for (let i = 0; i < ring.length; i++) {
      const [x0, z0] = ring[i]
      const [x1, z1] = ring[(i + 1) % ring.length]
      area += x0 * z1 - x1 * z0
    }
    // Trapezoid weights along the part.
    sum += Math.abs(area / 2) * (k === 0 || k === samples - 1 ? 0.5 : 1)
  }
  return (sum / (samples - 1)) * part.length
}

/** The lean of F2's wall 5 mm in from either end, at its foot and half
 *  way up the wall: the angle its normal makes with the horizontal, read
 *  the same way off the fitted wall patch (at the point of it nearest the
 *  definition's) and off the definition. The hollow's own slope is in
 *  both: half way up its slope is nought, at the foot it is not. */
function leanAtEnds(f: NetworkFeature, scan: Scan, part: SweptPart) {
  const r = readNetwork(new ScanPaths(scan.positions, scan.indices), f)
  const wall = r.fit!.patches[0].net
  const leanOf = (n: Vec3) => (Math.asin(Math.abs(n[2]) / Math.hypot(n[0], n[1], n[2])) * 180) / Math.PI
  const out: { y: number; where: string; fitted: number; truth: number }[] = []
  for (const y of [5, part.length - 5]) {
    const v = y / part.length
    const top = part.mark('cornerStart', v)
    for (const [where, u] of [['foot', 0.05 * top], ['mid-height', 0.5 * top]] as const) {
      const q = part.at(u, v)
      const e = 1e-4
      const a = part.at(u + e, v)
      const b = part.at(u, v + e)
      const du: Vec3 = [a[0] - q[0], a[1] - q[1], a[2] - q[2]]
      const dv: Vec3 = [b[0] - q[0], b[1] - q[1], b[2] - q[2]]
      const truth = leanOf([du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]])
      let best = Infinity
      let n: Vec3 = [0, 0, 1]
      const p: Vec3 = [0, 0, 0]
      const pu: Vec3 = [0, 0, 0]
      const pv: Vec3 = [0, 0, 0]
      for (let i = 0; i <= 80; i++) for (let j = 0; j <= 80; j++) {
        patchPoint(wall, i / 80, j / 80, p, pu, pv)
        const d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
        if (d < best) {
          best = d
          n = [pu[1] * pv[2] - pu[2] * pv[1], pu[2] * pv[0] - pu[0] * pv[2], pu[0] * pv[1] - pu[1] * pv[0]]
        }
      }
      out.push({ y, where, fitted: leanOf(n), truth })
    }
  }
  return out
}
