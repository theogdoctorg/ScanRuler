// SPDX-License-Identifier: AGPL-3.0-only
// The synthetic parts the surfacing tests are measured on, made here from
// their definitions rather than kept as files, so the true shape behind
// every scan point is known exactly. Each is a profile in the XZ plane
// that changes along Y, swept from y 0 to its length, and scanned on a grid
// with Gaussian noise along the normal (networkMeshes gridScan) at the
// spacing and noise of a good structured-light scan of a moulding.
//
// - blendFloorWall (F1): a floor and a wall leaning 5°, met through a
//   curvature-continuous blend whose setback grows 4 → 8 mm along the part.
//   A rolling-ball fillet cannot follow it: its curvature is nought where it
//   meets the floor and the wall, and its width changes.
// - twistingWall (F2): a wall whose lean grows 3 → 8° with a 1.2 mm hollow
//   at mid-height, rolling over a corner whose radius grows 4 → 10 mm into a
//   level lip. The corner is a true arc, tangent only (G1) at its ends, as
//   a moulding's radius is.
// - trough (F4): two walls leaning 5° outward, each met by the floor
//   through F1's blend — an open-ended tub section to be fitted, trimmed,
//   joined and thickened.
//
// And what the tests read off a model: how the scan lies against a mesh,
// and how the curvature across a network's shared curve jumps.

import type { Vec3 } from '../../../src/core/types'
import { NominalSurface, emptyHit } from '../../../src/core/deviation/surface'
import type { NetworkFeature } from '../core/features'
import type { NetworkFitResult } from '../core/networkFit'
import { curveDerivative, curvePoint, type PatchNet, patchPoint } from '../core/networkSpline'
import { gridScan, network } from './networkMeshes'

/** The scan's noise, σ along the normal, mm — a good structured-light scan
 *  of a moulding. */
export const SIGMA = 0.05
/** The scan's vertex spacing, mm. */
export const SPACING = 0.5

type P2 = [number, number]

/** A profile in the XZ plane, as dense points, with named places on it by
 *  their index. */
interface Profile {
  points: P2[]
  marks: Record<string, number>
}

/** A profile measured along itself: its points packed x, z, x, z…, their
 *  arc lengths, and each mark's share of the whole length. Packed, not as
 *  pairs: a part keeps a profile for every row of its scan, a few hundred
 *  of several thousand points each, and as pairs they cost a test worker
 *  most of a gigabyte. */
interface Measured {
  xz: Float64Array
  s: Float64Array
  length: number
  marks: Record<string, number>
}

function measure(p: Profile): Measured {
  const n = p.points.length
  const xz = new Float64Array(n * 2)
  const s = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    xz[i * 2] = p.points[i][0]
    xz[i * 2 + 1] = p.points[i][1]
    if (i > 0) s[i] = s[i - 1] + Math.hypot(xz[i * 2] - xz[i * 2 - 2], xz[i * 2 + 1] - xz[i * 2 - 1])
  }
  const length = s[n - 1]
  const marks: Record<string, number> = {}
  for (const [k, i] of Object.entries(p.marks)) marks[k] = s[i] / length
  return { xz, s, length, marks }
}

/** The profile's i-th point. */
const pointOf = (m: Measured, i: number): P2 => [m.xz[i * 2], m.xz[i * 2 + 1]]

/** The point at a share `u` of the profile's length; past either end,
 *  carried on straight along the end's direction. */
function pointAt(m: Measured, u: number): P2 {
  const target = u * m.length
  const n = m.s.length
  if (target <= 0 || target >= m.length) {
    const [a, b] = target <= 0 ? [pointOf(m, 0), pointOf(m, 1)] : [pointOf(m, n - 2), pointOf(m, n - 1)]
    const l = Math.hypot(b[0] - a[0], b[1] - a[1])
    const from = target <= 0 ? a : b
    const by = target <= 0 ? target : target - m.length
    return [from[0] + ((b[0] - a[0]) / l) * by, from[1] + ((b[1] - a[1]) / l) * by]
  }
  let lo = 0
  let hi = n - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (m.s[mid] <= target) lo = mid
    else hi = mid
  }
  const t = (target - m.s[lo]) / (m.s[hi] - m.s[lo] || 1)
  return [m.xz[lo * 2] + (m.xz[hi * 2] - m.xz[lo * 2]) * t, m.xz[lo * 2 + 1] + (m.xz[hi * 2 + 1] - m.xz[lo * 2 + 1]) * t]
}

/** Points from a to b, `step` mm apart, a included and b not. */
function line(a: P2, b: P2, step: number): P2[] {
  const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / step))
  return Array.from({ length: n }, (_, i): P2 => [a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n])
}

/** The quintic Hermite blend from p0 leaving along unit t0 to p1 arriving
 *  along unit t1, second derivatives nought at both ends: tangent and of
 *  no curvature where it meets two straight lines — curvature-continuous
 *  to both. a included, b not. */
function g2Blend(p0: P2, t0: P2, p1: P2, t1: P2, step: number): P2[] {
  const m = Math.hypot(p1[0] - p0[0], p1[1] - p0[1])
  const at = (t: number): P2 => {
    const t3 = t * t * t, t4 = t3 * t, t5 = t4 * t
    const h0 = 1 - 10 * t3 + 15 * t4 - 6 * t5
    const h1 = t - 6 * t3 + 8 * t4 - 3 * t5
    const h4 = -4 * t3 + 7 * t4 - 3 * t5
    const h5 = 10 * t3 - 15 * t4 + 6 * t5
    return [h0 * p0[0] + h1 * m * t0[0] + h4 * m * t1[0] + h5 * p1[0], h0 * p0[1] + h1 * m * t0[1] + h4 * m * t1[1] + h5 * p1[1]]
  }
  const n = Math.max(8, Math.ceil((1.6 * m) / step))
  return Array.from({ length: n }, (_, i) => at(i / n))
}

/** An arc about c of radius r from angle a0 to a1 (radians). a included,
 *  b not. */
function arc(c: P2, r: number, a0: number, a1: number, step: number): P2[] {
  const n = Math.max(8, Math.ceil((Math.abs(a1 - a0) * r) / step))
  return Array.from({ length: n }, (_, i): P2 => {
    const a = a0 + ((a1 - a0) * i) / n
    return [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]
  })
}

/** The profile's points are this far apart: far under the noise — a chord
 *  of this across the tightest bend, R4, strays from it by under 0.0001 mm. */
const STEP = 0.05
const deg = Math.PI / 180

/** A swept part: its profile at any y, its surface over (u, v) in [0, 1]²
 *  — u along the profile by length, v along y — and where each mark lies
 *  in u at a given v. */
export interface SweptPart {
  name: string
  length: number
  profile(y: number): Measured
  at(u: number, v: number): Vec3
  mark(name: string, v: number): number
  /** Let go of the profiles kept: a part's scan rows each keep one. */
  release(): void
}

function swept(name: string, length: number, make: (y: number) => Profile): SweptPart {
  const kept = new Map<number, Measured>()
  const profile = (y: number): Measured => {
    let m = kept.get(y)
    if (!m) {
      m = measure(make(y))
      kept.set(y, m)
    }
    return m
  }
  return {
    name,
    length,
    profile,
    at: (u, v) => {
      const y = v * length
      const [x, z] = pointAt(profile(y), u)
      return [x, y, z]
    },
    mark: (k, v) => profile(v * length).marks[k],
    release: () => kept.clear(),
  }
}

/** F1's floor-to-wall blend, its setback `setback(t)` at t = y / length on
 *  either face, the corner the floor and the wall would make at the origin,
 *  the wall leaning out by `lean` degrees. */
function floorWall(t: number, lean: number, setback: (t: number) => number, floor: number, height: number): Profile {
  const s = setback(t)
  const d: P2 = [Math.sin(lean * deg), Math.cos(lean * deg)]
  const p0: P2 = [-s, 0]
  const p1: P2 = [s * d[0], s * d[1]]
  const top: P2 = [(height / d[1]) * d[0], height]
  const a = line([-floor, 0], p0, STEP)
  const b = g2Blend(p0, [1, 0], p1, d, STEP)
  const c = line(p1, top, STEP)
  return { points: [...a, ...b, ...c, top], marks: { blendStart: a.length, blendEnd: a.length + b.length } }
}

/** The blend's setback along F1 and the trough: 4 mm at y 0, 8 at the far
 *  end. */
export const blendSetback = (t: number) => 4 + 4 * t

/** F1: a floor 40 mm deep and a wall 40 mm high leaning 5°, blended, 100 mm
 *  long. */
export function blendFloorWall(): SweptPart {
  const length = 100
  return swept('F1 floor-to-wall blend', length, (y) => floorWall(y / length, 5, blendSetback, 40, 40))
}

/** F2's lean, hollow, corner radius and bow along it, by t = y / length.
 *  None of them changes linearly along the part — what a wall that twists
 *  as it leans does, and what a ruled loft between stations cannot follow:
 *  through five stations the bow alone sags about half a millimetre between
 *  them. */
export const twist = {
  leanDeg: (t: number) => 3 + 5 * t * t * (3 - 2 * t),
  radius: (t: number) => 4 + 6 * t * t,
  /** How far the wall's foot bows out in plan at its middle, mm. */
  bow: 8,
  hollow: 1.2,
  height: 40,
  lip: 15,
}

/** F2: a wall 40 mm high, 150 mm long, bowed 8 mm in plan, its lean 3 → 8°,
 *  hollowed 1.2 mm at mid-height, rolling over a corner of R4 → R10 into a
 *  lip 15 mm wide. */
export function twistingWall(): SweptPart {
  const length = 150
  return swept('F2 twisting wall', length, (y) => {
    const t = y / length
    const a = twist.leanDeg(t) * deg
    const r = twist.radius(t)
    const H = twist.height
    const x0 = twist.bow * 4 * t * (1 - t)
    // sin² keeps the hollow's height and slope nought at both ends of the
    // wall, so the wall still meets the corner tangent.
    const wall: P2[] = []
    const n = Math.ceil(H / STEP)
    for (let i = 0; i < n; i++) {
      const z = (H * i) / n
      wall.push([z * Math.tan(a) - twist.hollow * Math.sin((Math.PI * z) / H) ** 2, z])
    }
    const top: P2 = [H * Math.tan(a), H]
    // The corner turns from the wall's direction (sin a, cos a) round to +x,
    // clockwise, about a centre to the wall's right.
    const c: P2 = [top[0] + r * Math.cos(a), top[1] - r * Math.sin(a)]
    const corner = arc(c, r, Math.PI - a, Math.PI / 2, STEP)
    const lipStart: P2 = [c[0], c[1] + r]
    const lip = line(lipStart, [lipStart[0] + twist.lip, lipStart[1]], STEP)
    const points: P2[] = [...wall, ...corner, ...lip, [lipStart[0] + twist.lip, lipStart[1]]]
    return { points: points.map(([x, z]): P2 => [x + x0, z]), marks: { cornerStart: wall.length, cornerEnd: wall.length + corner.length } }
  })
}

/** F4: a trough 100 mm long — a floor 60 mm across between two walls 40 mm
 *  high leaning out 5°, each blended to it as F1's is. The corners the
 *  floor and walls would make lie at x ±30. */
export function trough(): SweptPart {
  const length = 100
  const half = 30
  return swept('F4 trough', length, (y) => {
    const right = floorWall(y / length, 5, blendSetback, half, 40)
    const pts = right.points.map(([x, z]): P2 => [x + half, z])
    // The floor's points are shared: the left side mirrored, from the top
    // of its wall down to the floor's middle.
    const left = pts.slice(1).reverse().map(([x, z]): P2 => [-x, z])
    const mid = left.length
    return {
      points: [...left, ...pts],
      marks: {
        leftEnd: mid - right.marks.blendStart,
        leftStart: mid - right.marks.blendEnd,
        rightStart: mid + right.marks.blendStart,
        rightEnd: mid + right.marks.blendEnd,
      },
    }
  })
}

/** A swept part scanned: grid cells about SPACING apart, noise SIGMA along
 *  the normal, seeded — and each vertex's (u, v), for picking zones of it. */
export function scanOf(part: SweptPart, seed = 11) {
  const across = part.profile(0).length
  const nu = Math.ceil(across / SPACING)
  const nv = Math.ceil(part.length / SPACING)
  const m = gridScan(nu, nv, part.at, { noise: SIGMA, seed })
  const u = new Float32Array((nu + 1) * (nv + 1))
  const v = new Float32Array((nu + 1) * (nv + 1))
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
    u[j * (nu + 1) + i] = i / nu
    v[j * (nu + 1) + i] = j / nv
  }
  return { ...m, u, v, vertices: (nu + 1) * (nv + 1) }
}

/** A network of one row of cells across a swept part, end to end along it:
 *  its curves along the part at the marks named (each following the mark
 *  as it moves across, by `grips` grips), the ends of the part across it,
 *  and a seed in each cell. Every curve not marked a crease is held
 *  tangent, and those at the marks' indices in `g2` curvature-continuous
 *  too. A mark of 0 or 1 is the scan's own rim. */
export function stripNetwork(id: number, part: SweptPart, marks: (string | number)[], grips = 6, creases: number[] = [], g2: number[] = []): NetworkFeature {
  const u = (m: string | number, v: number) => (typeof m === 'number' ? m : part.mark(m, v))
  const cols = marks.length - 1
  const nodes: Record<number, Vec3> = {}
  // Node k at v 0, cols + 1 + k at v 1.
  marks.forEach((m, k) => {
    nodes[k + 1] = part.at(u(m, 0), 0)
    nodes[cols + 2 + k] = part.at(u(m, 1), 1)
  })
  const curves: { from: number; to: number; via: Vec3[]; crease?: boolean }[] = []
  // Along the part, at each mark.
  marks.forEach((m, k) => {
    const via = Array.from({ length: grips }, (_, g) => {
      const v = (g + 1) / (grips + 1)
      return part.at(u(m, v), v)
    })
    curves.push({ from: k + 1, to: cols + 2 + k, via, ...(creases.includes(k) ? { crease: true } : {}) })
  })
  // Across the part, at either end, between neighbouring marks.
  for (const [v, base] of [[0, 1], [1, cols + 2]] as const) {
    for (let k = 0; k < cols; k++) {
      const a = u(marks[k], v)
      const b = u(marks[k + 1], v)
      const n = Math.max(1, Math.round(((b - a) * part.profile(v * part.length).length) / 4))
      const via = Array.from({ length: n - 1 }, (_, g) => part.at(a + ((b - a) * (g + 1)) / n, v))
      curves.push({ from: base + k, to: base + k + 1, via })
    }
  }
  const seeds = Array.from({ length: cols }, (_, k) => part.at((u(marks[k], 0.5) + u(marks[k + 1], 0.5)) / 2, 0.5))
  const f = network(id, nodes, curves, seeds)
  // The curves along the part are the first, in the marks' order.
  return { ...f, name: `${part.name} network`, curves: f.curves.map((c, i) => (g2.includes(i) ? { ...c, continuity: 'G2' as const } : c)) }
}

/** How the scan lies against a model's mesh: unsigned distance from each
 *  chosen scan vertex to the mesh — the share within ±T, RMS, 95th
 *  percentile and largest. `only` picks the vertices read; all by default. */
export function deviation(mesh: { positions: Float32Array; indices: Uint32Array }, scan: { positions: Float32Array }, T: number, only?: (i: number) => boolean) {
  const surface = new NominalSurface(mesh.positions, mesh.indices)
  const hit = emptyHit()
  const p = scan.positions
  const d: number[] = []
  for (let i = 0; i < p.length / 3; i++) {
    if (only && !only(i)) continue
    if (!surface.closest(p[i * 3], p[i * 3 + 1], p[i * 3 + 2], hit)) continue
    d.push(hit.distance)
  }
  d.sort((a, b) => a - b)
  const n = d.length
  return {
    points: n,
    within: d.filter((x) => x <= T).length / n,
    rms: Math.sqrt(d.reduce((s, x) => s + x * x, 0) / n),
    p95: d[Math.floor(0.95 * (n - 1))],
    max: d[n - 1],
  }
}

/** A mesh of the surface `at` over [0, 1]², n × n cells, noise-free. */
export function meshOf(at: (u: number, v: number) => Vec3, nu: number, nv: number) {
  return gridScan(nu, nv, at)
}

/** The ruled surface between profiles of the part at `stations` evenly
 *  along it, each pair joined by straight lines between points at the same
 *  share of their lengths — a ruled loft through exact stations, the best a
 *  ruled loft can do. */
export function ruledThrough(part: SweptPart, stations: number) {
  return (u: number, v: number): Vec3 => {
    const k = Math.min(stations - 2, Math.floor(v * (stations - 1)))
    const v0 = k / (stations - 1)
    const v1 = (k + 1) / (stations - 1)
    const t = (v - v0) / (v1 - v0)
    const a = part.at(u, v0)
    const b = part.at(u, v1)
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
  }
}

// ---- curvature across a network's shared curves -----------------------------

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1
  return [a[0] / l, a[1] / l, a[2] / l]
}

/** The (u, v) of the patch nearest q: a coarse search, then Gauss–Newton. */
function project(net: PatchNet, q: Vec3): [number, number] {
  const p: Vec3 = [0, 0, 0]
  let best = Infinity
  let bu = 0
  let bv = 0
  const n = 40
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) {
    patchPoint(net, i / n, j / n, p)
    const d = dot(sub(p, q), sub(p, q))
    if (d < best) {
      best = d
      bu = i / n
      bv = j / n
    }
  }
  const du: Vec3 = [0, 0, 0]
  const dv: Vec3 = [0, 0, 0]
  for (let k = 0; k < 20; k++) {
    patchPoint(net, bu, bv, p, du, dv)
    const r = sub(q, p)
    const a = dot(du, du), b = dot(du, dv), c = dot(dv, dv)
    const det = a * c - b * b || 1e-30
    const x = (c * dot(r, du) - b * dot(r, dv)) / det
    const y = (a * dot(r, dv) - b * dot(r, du)) / det
    bu = Math.min(1, Math.max(0, bu + x))
    bv = Math.min(1, Math.max(0, bv + y))
  }
  return [bu, bv]
}

/** The patch's normal curvature at (u, v) in the direction w (in its
 *  tangent plane), with its normal turned to agree with `side`: second
 *  derivatives by differences of the first, one-sided at the patch's edge. */
function normalCurvature(net: PatchNet, u: number, v: number, w: Vec3, side: Vec3): number {
  const h = 1e-4
  const first = (uu: number, vv: number) => {
    const p: Vec3 = [0, 0, 0]
    const du: Vec3 = [0, 0, 0]
    const dv: Vec3 = [0, 0, 0]
    patchPoint(net, uu, vv, p, du, dv)
    return { du, dv }
  }
  // d/dt of f at t in [0, 1], second order, one-sided at an end.
  const diff = (f: (t: number) => Vec3, t: number): Vec3 => {
    if (t - h < 0) {
      const a = f(t), b = f(t + h), c = f(t + 2 * h)
      return [(-3 * a[0] + 4 * b[0] - c[0]) / (2 * h), (-3 * a[1] + 4 * b[1] - c[1]) / (2 * h), (-3 * a[2] + 4 * b[2] - c[2]) / (2 * h)]
    }
    if (t + h > 1) {
      const a = f(t), b = f(t - h), c = f(t - 2 * h)
      return [(3 * a[0] - 4 * b[0] + c[0]) / (2 * h), (3 * a[1] - 4 * b[1] + c[1]) / (2 * h), (3 * a[2] - 4 * b[2] + c[2]) / (2 * h)]
    }
    const a = f(t + h), b = f(t - h)
    return [(a[0] - b[0]) / (2 * h), (a[1] - b[1]) / (2 * h), (a[2] - b[2]) / (2 * h)]
  }
  const { du, dv } = first(u, v)
  const suu = diff((t) => first(t, v).du, u)
  const svv = diff((t) => first(u, t).dv, v)
  const suv = diff((t) => first(u, t).du, v)
  let n = unit(cross(du, dv))
  if (dot(n, side) < 0) n = [-n[0], -n[1], -n[2]]
  // w = a du + b dv, by least squares in the tangent plane.
  const E = dot(du, du), F = dot(du, dv), G = dot(dv, dv)
  const det = E * G - F * F
  const a = (G * dot(w, du) - F * dot(w, dv)) / det
  const b = (E * dot(w, dv) - F * dot(w, du)) / det
  const L = dot(suu, n), M = dot(suv, n), N = dot(svv, n)
  return (a * a * L + 2 * a * b * M + b * b * N) / (a * a * E + 2 * a * b * F + b * b * G)
}

/** Along each shared curve of a fitted network, at `samples` points inside
 *  its ends: the normal curvature of the two patches straight across it,
 *  their normals turned to agree, and the largest jump between them — in
 *  1/mm, and relative to the larger of the two or 1/`reference` mm,
 *  whichever is larger, so a jump between two near-flat faces is not read
 *  as a large share of nothing. */
export function curvatureAcross(fit: NetworkFitResult, samples = 24, reference = 100) {
  return fit.shared.map((s) => {
    const c = fit.curves.get(s.curve)!
    const [a, b] = s.patches.map((i) => fit.patches[i].net)
    let worst = 0
    let worstRel = 0
    let at: Vec3 = [0, 0, 0]
    const pair: [number, number][] = []
    for (let k = 1; k <= samples; k++) {
      const t = 0.05 + (0.9 * (k - 0.5)) / samples
      const q = curvePoint(c.poles, c.spans, t)
      const tangent = unit(curveDerivative(c.poles, c.spans, t))
      const [ua, va] = project(a, q)
      const pa: Vec3 = [0, 0, 0]
      const dua: Vec3 = [0, 0, 0]
      const dva: Vec3 = [0, 0, 0]
      patchPoint(a, ua, va, pa, dua, dva)
      const na = unit(cross(dua, dva))
      const w = unit(cross(na, tangent))
      const ka = normalCurvature(a, ua, va, w, na)
      const [ub, vb] = project(b, q)
      const kb = normalCurvature(b, ub, vb, w, na)
      const jump = Math.abs(ka - kb)
      const rel = jump / Math.max(Math.abs(ka), Math.abs(kb), 1 / reference)
      pair.push([ka, kb])
      if (rel > worstRel) {
        worstRel = rel
        worst = jump
        at = q
      }
    }
    return { curve: s.curve, crease: s.crease, angle: s.angle, jump: worst, relative: worstRel, at, pairs: pair }
  })
}
