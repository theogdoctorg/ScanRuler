// SPDX-License-Identifier: AGPL-3.0-only
// Where a fitted patch bends tightest, and how tightly the scan bends at the
// same place the same way. A thicken refusal names a radius, and an agent
// reading one had no way to tell a round the part really has from a patch
// following the scan's noise beside a node: on the upper shroud the fit
// "bent at R1.29" where the scan's round, measured afterwards in code, was
// R2.8–3.7, and some forty calls went into fairing and spans before that
// was known. Both numbers side by side make that one read.
import type { Vec3 } from '../../../src/core/types'
import { patchPoint, type PatchNet } from './networkSpline'

/** A patch's tightest bend, and the scan's at the same point and way. */
export interface PatchBend {
  /** The tightest principal radius of the fitted patch, mm. */
  radius: number
  /** Where on the patch it is. */
  at: Vec3
  /** The way the patch bends there: unit, towards its centre of curvature. */
  toward: Vec3
  /** The scan's radius at `at` in the same tangent direction, mm: positive
   *  bending the same way as the patch, negative the other way, FLAT_RADIUS
   *  where it reads flatter than that; null where too few of the network's
   *  points lie near. */
  scanRadius: number | null
  /** The half-width of the neighbourhood the scan's radius was read over,
   *  mm, and how many points it held. */
  window: number
  points: number
}

/** Grid of (u, v) cell centres a patch is read at, per side. The centres
 *  stay off the patch's own edge, where the noise-driven bends sit within
 *  a few hundredths of the parameter: 24 puts the outermost 1/48 in. */
const BEND_GRID = 24
/** A radius reported as flat. */
export const FLAT_RADIUS = 1e4
/** The neighbourhood the scan's bend is read over scales with the bend the
 *  patch claims — wide enough that the scan's noise (a few hundredths)
 *  stays small against the quadric's curvature, narrow enough not to
 *  reach past a round that tight (a window wider than the radius would
 *  take points round the far side of it) — within these bounds, mm. */
const WINDOW_SHARE = 0.8
const WINDOW_MIN = 1
const WINDOW_MAX = 3
/** Fewest points a quadric is fitted to. */
const QUADRIC_MIN = 12

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1
  return [a[0] / l, a[1] / l, a[2] / l]
}

/** The patch's principal curvatures at (u, v), signed along its normal n
 *  (positive bending towards n), and the tangent direction of the larger
 *  in size. The second derivatives are the first's central differences. */
export function principalAt(net: PatchNet, u: number, v: number): { k: number; dir: Vec3; n: Vec3; p: Vec3 } | null {
  const h = 1e-4
  const p: Vec3 = [0, 0, 0]
  const du: Vec3 = [0, 0, 0]
  const dv: Vec3 = [0, 0, 0]
  patchPoint(net, u, v, p, du, dv)
  const firsts = (uu: number, vv: number): [Vec3, Vec3] => {
    const q: Vec3 = [0, 0, 0]
    const a: Vec3 = [0, 0, 0]
    const b: Vec3 = [0, 0, 0]
    patchPoint(net, uu, vv, q, a, b)
    return [a, b]
  }
  const [uA] = firsts(u + h, v)
  const [uB] = firsts(u - h, v)
  const [vuA, vA] = firsts(u, v + h)
  const [vuB, vB] = firsts(u, v - h)
  const suu: Vec3 = [(uA[0] - uB[0]) / (2 * h), (uA[1] - uB[1]) / (2 * h), (uA[2] - uB[2]) / (2 * h)]
  const svv: Vec3 = [(vA[0] - vB[0]) / (2 * h), (vA[1] - vB[1]) / (2 * h), (vA[2] - vB[2]) / (2 * h)]
  const suv: Vec3 = [(vuA[0] - vuB[0]) / (2 * h), (vuA[1] - vuB[1]) / (2 * h), (vuA[2] - vuB[2]) / (2 * h)]
  const n = unit(cross(du, dv))
  const E = dot(du, du), F = dot(du, dv), G = dot(dv, dv)
  const L = dot(suu, n), M = dot(suv, n), N = dot(svv, n)
  const det = E * G - F * F
  if (!(det > 1e-30)) return null
  // The shape operator I⁻¹ II, its eigenvalues the principal curvatures.
  const a = (G * L - F * M) / det
  const b = (G * M - F * N) / det
  const c = (E * M - F * L) / det
  const d = (E * N - F * M) / det
  const half = (a + d) / 2
  const spread = Math.sqrt(Math.max(0, half * half - (a * d - b * c)))
  const k1 = half + spread
  const k2 = half - spread
  const k = Math.abs(k1) >= Math.abs(k2) ? k1 : k2
  // Its eigenvector (x, y) in (du, dv): (b, k − a) or (k − d, c), whichever
  // is the longer — the other vanishes where the operator is diagonal.
  const e1: [number, number] = [b, k - a]
  const e2: [number, number] = [k - d, c]
  const [x, y] = Math.hypot(...e1) >= Math.hypot(...e2) ? e1 : e2
  const dir: Vec3 = Math.hypot(x, y) > 1e-30 ? unit([x * du[0] + y * dv[0], x * du[1] + y * dv[1], x * du[2] + y * dv[2]]) : unit(du)
  return Number.isFinite(k) ? { k, dir, n, p } : null
}

/** The patch's tightest principal bend over a grid of its (u, v). */
export function tightestOfNet(net: PatchNet): { radius: number; at: Vec3; toward: Vec3; dir: Vec3 } | null {
  let best: { k: number; dir: Vec3; n: Vec3; p: Vec3 } | null = null
  for (let i = 0; i < BEND_GRID; i++) {
    for (let j = 0; j < BEND_GRID; j++) {
      const r = principalAt(net, (i + 0.5) / BEND_GRID, (j + 0.5) / BEND_GRID)
      if (r && (!best || Math.abs(r.k) > Math.abs(best.k))) best = r
    }
  }
  if (!best || !(Math.abs(best.k) > 1 / FLAT_RADIUS)) return null
  const s = Math.sign(best.k)
  return { radius: 1 / Math.abs(best.k), at: best.p, toward: [s * best.n[0], s * best.n[1], s * best.n[2]], dir: best.dir }
}

/**
 * The scan's normal curvature at `at` in tangent direction `dir`, signed
 * along `toward`: a quadric height field z = a x² + b xy + c y² + d x + e y
 * + f fitted by least squares to the points within `window` of `at`, in the
 * frame (dir, toward × dir, toward). Its curvature along x at the origin is
 * 2a / (1 + d²)^1.5; the patch lies on the scan, so d is small and the
 * tilt it stands for is taken in that way, not by a full frame of the
 * quadric's own. Points are the network's own — the ones its patches were
 * fitted to — so a thin wall's other skin, a wall's thickness away, is
 * never among them.
 */
export function scanBendAt(clouds: readonly Float64Array[], at: Vec3, toward: Vec3, dir: Vec3, window: number): { k: number; points: number } | null {
  const z = unit(toward)
  // dir made square to z, in case the patch's tangent and the normal given
  // are a hair apart.
  const x = unit([dir[0] - dot(dir, z) * z[0], dir[1] - dot(dir, z) * z[1], dir[2] - dot(dir, z) * z[2]])
  const y = cross(z, x)
  // Normal equations of the six coefficients.
  const A = new Float64Array(36)
  const r = new Float64Array(6)
  const w2 = window * window
  let count = 0
  const row = new Float64Array(6)
  for (const xyz of clouds) {
    for (let i = 0; i + 2 < xyz.length; i += 3) {
      const q: Vec3 = [xyz[i] - at[0], xyz[i + 1] - at[1], xyz[i + 2] - at[2]]
      if (dot(q, q) > w2) continue
      const px = dot(q, x)
      const py = dot(q, y)
      const pz = dot(q, z)
      row[0] = px * px
      row[1] = px * py
      row[2] = py * py
      row[3] = px
      row[4] = py
      row[5] = 1
      for (let m = 0; m < 6; m++) {
        r[m] += row[m] * pz
        for (let n = 0; n < 6; n++) A[m * 6 + n] += row[m] * row[n]
      }
      count++
    }
  }
  if (count < QUADRIC_MIN) return null
  const c = solve6(A, r)
  if (!c) return null
  const k = (2 * c[0]) / Math.pow(1 + c[3] * c[3], 1.5)
  return Number.isFinite(k) ? { k, points: count } : null
}

/** A 6 × 6 system by Gaussian elimination with partial pivoting; null
 *  where it is singular (points on a line, say). */
function solve6(A: Float64Array, b: Float64Array): Float64Array | null {
  const n = 6
  const m = Float64Array.from(A)
  const x = Float64Array.from(b)
  const scale = Math.max(1e-300, ...Array.from(m, Math.abs))
  for (let col = 0; col < n; col++) {
    let piv = col
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r * n + col]) > Math.abs(m[piv * n + col])) piv = r
    if (!(Math.abs(m[piv * n + col]) > 1e-12 * scale)) return null
    if (piv !== col) {
      for (let k = 0; k < n; k++) [m[col * n + k], m[piv * n + k]] = [m[piv * n + k], m[col * n + k]]
      ;[x[col], x[piv]] = [x[piv], x[col]]
    }
    for (let r = col + 1; r < n; r++) {
      const f = m[r * n + col] / m[col * n + col]
      for (let k = col; k < n; k++) m[r * n + k] -= f * m[col * n + k]
      x[r] -= f * x[col]
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = x[r]
    for (let k = r + 1; k < n; k++) s -= m[r * n + k] * x[k]
    x[r] = s / m[r * n + r]
  }
  return x
}

/** Each patch's tightest bend beside the scan's, as PatchBend; null for a
 *  patch flat everywhere. */
export function bendsOf(nets: readonly PatchNet[], clouds: readonly Float64Array[]): (PatchBend | null)[] {
  return nets.map((net) => {
    const t = tightestOfNet(net)
    if (!t) return null
    const window = Math.min(WINDOW_MAX, Math.max(WINDOW_MIN, WINDOW_SHARE * t.radius))
    const s = scanBendAt(clouds, t.at, t.toward, t.dir, window)
    const scanRadius = s === null ? null : Math.abs(s.k) < 1 / FLAT_RADIUS ? FLAT_RADIUS : 1 / s.k
    return { radius: t.radius, at: t.at, toward: t.toward, scanRadius, window, points: s?.points ?? 0 }
  })
}
