// SPDX-License-Identifier: AGPL-3.0-only
// A Patch network written the way an agent thinks of one: its corners
// named, and each patch given by its corners in order (reverse.network
// create/edit `nodes`, `patches`), and read before it is made (`check`).
// Curves whose ends miss each other by more than snap close nothing; the
// same ends named meet exactly. A quad whose two side corners turn under
// the 30° rule reads as two sides and is refused; given as a patch, its
// corners are those given and it fills. A 2 × 2 grid given as four
// patches shares its inner curves. A check changes nothing and says what
// would be made, where ends missed and which nodes turn near 30°. On a
// gently curved noisy sheet, in the in-process worker.
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Vec3 } from '../../../src/core/types'
import type { SceneManager } from '../../../src/viewer/SceneManager'
import { refused, run, soupOf, startHeadless, stlBytes, undoLabels, type Headless } from '../../../tests/commandKit'
import { createReverseSession, installReverseSession, type ReverseSession } from '../app/reSession'
import { ReClient } from '../core/reClient'
import plugin from '../plugin'
import { gridScan } from './networkMeshes'
import { localKernel } from './reLocal'
import { resetReverse } from './reReset'

vi.setConfig({ testTimeout: 300_000 })

const NOISE = 0.01
const sheet = (u: number, v: number): Vec3 => [100 * u, 80 * v, 3 * Math.sin(2 * u) * Math.cos(v)]
const mesh = gridScan(120, 96, sheet, { noise: NOISE })
/** A point of the sheet by its x and y, mm. */
const P = (x: number, y: number): Vec3 => sheet(x / 100, y / 80)

const scene = { scanPositions: () => mesh.positions, scanIndices: () => Uint32Array.from(mesh.indices) } as unknown as SceneManager

let headless: Headless
let session: ReverseSession
const stops: (() => void)[] = []

beforeAll(async () => {
  plugin.install?.()
  headless = await startHeadless()
  session = createReverseSession({ sceneRef: { current: scene }, kernel: () => new ReClient(localKernel()) })
  stops.push(installReverseSession(session), session.watch())
  await run('scan.open', { bytes: stlBytes(soupOf(mesh)), name: 'sheet.stl', discard: true })
}, 120_000)
afterAll(() => {
  for (const stop of stops) stop()
  headless.stop()
})
beforeEach(resetReverse)

interface Made {
  result?: { status: string; message?: string }
  line: string
  curves?: number[][]
  added?: number[][]
  names?: Record<string, number>
  named?: { name: string; node: number; on: string }[]
  placed?: { patch: number; corners: number[]; cell: number }[]
  notPlaced?: { patch: number; refused: string }[]
  patches?: { patch: number; rms: number }[]
  refused?: unknown[]
  openEnds?: unknown[]
}
interface Read {
  counts: { nodes: number; curves: number; cells: number; patches: number }
  worstAngle: number
  worstGap: number
  cells: { cell: number; sides?: number; refused?: string }[]
  curves: { id: number; angle?: number }[]
  nodes: { id: number; at: Vec3 }[]
}
interface Checked {
  check: true
  changed: false
  counts: { nodes: number; curves: number; cells: number; wouldFill: number }
  cells: { cell: number; sides?: number; corners?: number[]; refused?: string }[]
  unfilled?: { seed: Vec3; sides: number }[]
  openEnds?: { node: number; nearestNode?: { node: number; mm: number }; nearestCurve?: { curve: number; mm: number } }[]
  faces: { nodes: number[]; curves: number[]; turns: number[]; sidesByRule: number }[]
  near30?: { node: number; turn: number }[]
  names?: Record<string, number>
  placed?: unknown[]
  notPlaced?: { patch: number; refused: string }[]
}

/** A quad's corners, on the sheet. */
const A = P(20, 20)
const B = P(60, 20)
const C = P(60, 60)
const D = P(20, 60)
/** A point moved in x and y on the sheet, mm. */
const off = (p: Vec3, dx: number, dy: number): Vec3 => P(p[0] + dx, p[1] + dy)

describe('patch networks by named corners and patches', () => {
  it('closes a loop by names where the same ends given as points miss by more than snap', async () => {
    // Each curve's start 0.8 mm from the end before it: four open gaps —
    // but the first curve's start lies within snap of the last curve's run,
    // given after it, and joins it there once every curve is placed.
    const loose = [
      { points: [A, B] },
      { points: [off(B, 0.6, 0.5), C] },
      { points: [off(C, -0.5, 0.6), D] },
      { points: [off(D, -0.6, -0.5), off(A, 0.5, -0.6)] },
    ]
    const missed = await refused('reverse.network.create', { curves: loose })
    expect(missed.message).toMatch(/close no region .* 6 curve ends meet no other/)
    // The refusal says how far each end came from meeting.
    expect(missed.message).toMatch(/0\.\d+ mm from node \d+/)
    // A check lists each open end with the nearest node: under 1 mm.
    const looked = await run<Checked>('reverse.network.create', { curves: loose, check: true })
    expect(looked.openEnds?.length).toBe(6)
    const closed = (looked as unknown as { closed: { mm: number; on: string }[] }).closed
    expect(closed.length).toBe(1)
    // How far the end moved: onto the end node of the run it lay beside.
    expect(closed[0].mm).toBeLessThan(1)
    for (const o of looked.openEnds ?? []) expect(o.nearestNode!.mm).toBeLessThan(1)
    expect(looked.counts.wouldFill).toBe(0)

    const steps = undoLabels().length
    const named = await run<Made>('reverse.network.create', {
      name: 'Quad',
      nodes: [
        { name: 'A', at: A },
        { name: 'B', at: off(B, 0.6, 0.5) },
        { name: 'C', at: C },
        { name: 'D', at: D },
      ],
      curves: [{ points: ['A', 'B'] }, { points: ['B', 'C'] }, { points: ['C', 'D'] }, { points: ['D', 'A'] }],
    })
    expect(named.result?.status, named.result?.message).toBe('ok')
    expect(named.patches?.length).toBe(1)
    expect(named.openEnds).toBeUndefined()
    expect(Object.keys(named.names ?? {}).sort()).toEqual(['A', 'B', 'C', 'D'])
    expect(named.named?.every((n) => n.on === 'new')).toBe(true)
    expect(undoLabels().length).toBe(steps + 1)
    const read = await run<Read>('reverse.network.read', { feature: 'Quad' })
    expect(read.counts).toMatchObject({ nodes: 4, curves: 4, cells: 1, patches: 1 })
  })

  it('fills a quad whose side corners turn under 30° when given as a patch, and the check says why the curves alone do not', async () => {
    // A flat diamond: the corners at B′ and D′ turn about 23°.
    const nodes = [
      { name: 'W', at: P(20, 40) },
      { name: 'S', at: P(50, 34) },
      { name: 'E', at: P(80, 40) },
      { name: 'N', at: P(50, 46) },
    ]
    const loop = [{ points: ['W', 'S'] }, { points: ['S', 'E'] }, { points: ['E', 'N'] }, { points: ['N', 'W'] }]
    const steps = undoLabels().length
    const checked = await run<Checked>('reverse.network.create', { nodes, curves: loop, check: true })
    expect(checked.check).toBe(true)
    expect(checked.changed).toBe(false)
    expect(checked.counts.wouldFill).toBe(0)
    expect(checked.unfilled).toBeUndefined()
    // One face — the loop's inside — read as two sides by the rule, its
    // two side corners near 30°.
    const inside = checked.faces.find((f) => f.nodes.length === 4)!
    expect(inside.sidesByRule).toBe(2)
    const S = checked.names!.S
    const N = checked.names!.N
    expect(checked.near30?.map((n) => n.node).sort()).toEqual([S, N].sort())
    for (const n of checked.near30 ?? []) expect(n.turn).toBeGreaterThan(18)
    // A check made nothing: no undo step.
    expect(undoLabels().length).toBe(steps)
    expect((await refused('reverse.network.read', { feature: 'Patch network 1' })).code).toBe('not_found')

    // The curves alone close no region of three or more sides.
    expect((await refused('reverse.network.create', { nodes, curves: loop, fill: 'all' })).message).toMatch(/close no region/)
    // Given as a patch, its corners are the four given.
    const made = await run<Made>('reverse.network.create', { name: 'Diamond', nodes, patches: [{ corners: ['W', 'S', 'E', 'N'] }] })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.placed).toEqual([{ patch: 0, corners: Object.values(made.names!).slice(0, 4), cell: 0 }])
    expect(made.patches?.length).toBe(1)
    expect(made.patches![0].rms).toBeLessThan(3 * NOISE)
    const read = await run<Read>('reverse.network.read', { feature: 'Diamond' })
    expect(read.cells.map((c) => c.sides)).toEqual([4])
  })

  it('makes a 2 × 2 grid of four patches by named corners, the inner curves shared and tangent', async () => {
    const xs = [15, 50, 85]
    const ys = [12, 40, 68]
    const nodes = ys.flatMap((y, j) => xs.map((x, i) => ({ name: `n${i}${j}`, at: P(x, y) })))
    const patches = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ].map(([i, j]) => ({ corners: [`n${i}${j}`, `n${i + 1}${j}`, `n${i + 1}${j + 1}`, `n${i}${j + 1}`] }))
    const made = await run<Made>('reverse.network.create', { name: 'Grid', nodes, patches })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.placed?.length).toBe(4)
    expect(made.notPlaced).toBeUndefined()
    const read = await run<Read>('reverse.network.read', { feature: 'Grid' })
    // Nine nodes, twelve curves: each inner side drawn once and shared.
    expect(read.counts).toMatchObject({ nodes: 9, curves: 12, cells: 4, patches: 4 })
    expect(read.cells.map((c) => c.sides)).toEqual([4, 4, 4, 4])
    const inner = read.curves.filter((c) => c.angle !== undefined)
    expect(inner.length).toBe(4)
    for (const c of inner) expect(c.angle).toBeLessThan(0.5)
    expect(read.worstGap).toBeLessThan(0.005)
  })

  it('adds a patch beside one by its nodes in an edit, reusing the side they share', async () => {
    const made = await run<Made>('reverse.network.create', { name: 'Two', nodes: [{ name: 'A', at: A }, { name: 'B', at: B }, { name: 'C', at: C }, { name: 'D', at: D }], patches: [{ corners: ['A', 'B', 'C', 'D'] }] })
    expect(made.result?.status, made.result?.message).toBe('ok')
    const { B: b, C: c } = made.names!
    const steps = undoLabels().length
    // Checked first: nothing changes, one more cell would fill.
    const looked = await run<Checked>('reverse.network.edit', { feature: 'Two', nodes: [{ name: 'F', at: P(90, 20) }, { name: 'G', at: P(90, 60) }], patches: [{ corners: [{ node: b }, 'F', 'G', { node: c }] }], check: true })
    expect(looked.counts.wouldFill).toBe(2)
    expect(undoLabels().length).toBe(steps)
    const edited = await run<Made>('reverse.network.edit', { feature: 'Two', nodes: [{ name: 'F', at: P(90, 20) }, { name: 'G', at: P(90, 60) }], patches: [{ corners: [{ node: b }, 'F', 'G', { node: c }] }] })
    expect(edited.result?.status, edited.result?.message).toBe('ok')
    expect(edited.placed?.[0].cell).toBe(1)
    expect(undoLabels().length).toBe(steps + 1)
    const read = await run<Read>('reverse.network.read', { feature: 'Two' })
    // Four curves and three new ones: B–C is shared, not drawn again.
    expect(read.counts).toMatchObject({ nodes: 6, curves: 7, cells: 2, patches: 2 })
    // A check alone reads the network as it is.
    const now = await run<Checked>('reverse.network.edit', { feature: 'Two', check: true })
    expect(now.counts).toMatchObject({ nodes: 6, curves: 7, cells: 2, wouldFill: 2 })
    expect(now.openEnds).toBeUndefined()
  })

  it('says a patch fitted to few of the scan’s points is the blend of its sides', async () => {
    // 1.5 mm wide on a scan of 0.83 mm spacing: no scan point inside it.
    const made = await run<Made & { fewPoints?: { patch: number; points: number }[]; fewNote?: string }>('reverse.network.create', { name: 'Thin', patches: [{ corners: [P(20, 20.3), P(50, 20.3), P(50, 21.8), P(20, 21.8)] }] })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.fewPoints?.[0].patch).toBe(0)
    expect(made.fewPoints![0].points).toBeLessThan(16)
    expect(made.fewNote).toMatch(/blend of its sides/)
    const read = await run<{ fewPoints?: unknown[] }>('reverse.network.read', { feature: 'Thin', detail: 'brief' })
    expect(read.fewPoints?.length).toBe(1)
    // A cell of ordinary size says nothing of it.
    const wide = await run<Made & { fewPoints?: unknown[] }>('reverse.network.create', { name: 'Wide', patches: [{ corners: [A, B, C, D] }] })
    expect(wide.fewPoints).toBeUndefined()
  })

  it('says why a patch is not placed, and refuses names it was not given', async () => {
    // Two corners within snap of each other land on one node.
    const twice = await refused('reverse.network.create', { patches: [{ corners: [A, off(A, 0.2, 0.1), C, D] }] })
    expect(twice.message).toMatch(/patches\[0\]: corners 0 and 1 land on one node/)
    // Beside a good one, the bad one is said and the good one made.
    const some = await run<Made>('reverse.network.create', { name: 'Some', patches: [{ corners: [A, B, C, D] }, { corners: [P(70, 20), P(70.1, 20.1), P(90, 60)] }] })
    expect(some.result?.status, some.result?.message).toBe('ok')
    expect(some.placed?.length).toBe(1)
    expect(some.notPlaced?.[0].patch).toBe(1)
    expect((await refused('reverse.network.create', { curves: [{ points: ['Q', B] }] })).message).toMatch(/no node is named “Q”/)
    expect((await refused('reverse.network.create', { nodes: [{ name: 'A', at: A }, { name: 'A', at: B }], curves: [{ points: ['A', C] }] })).message).toMatch(/named twice/)
    expect((await refused('reverse.network.create', { patches: [{ corners: [A, B, C], sides: [[]] }] })).message).toMatch(/1 given for 3 corners/)
    expect((await refused('reverse.network.create', {})).message).toMatch(/Give curves, patches or both/)
  })
})

describe('open ends joined after placing, close, and corners held', () => {
  it('joins an earlier curve’s end to the run of a curve given after it', async () => {
    // The divider first; the outer loop after, its sides running past the
    // divider's ends with no point there. Placed in one pass, the
    // divider's ends would be left open.
    const made = await run<Made & { closed?: { node: number; on: string; of?: number }[] }>('reverse.network.create', {
      name: 'Halves',
      curves: [{ points: [P(40, 20), P(40, 60)] }, { points: [A, B] }, { points: [B, C] }, { points: [C, D] }, { points: [D, A] }],
    })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.closed?.map((c) => c.on)).toEqual(['curve', 'curve'])
    expect(made.patches?.length).toBe(2)
    expect(made.openEnds).toBeUndefined()
  })

  it('meets two open ends within close at their middle, and leaves them without it', async () => {
    const loop = [{ points: [A, B] }, { points: [B, C] }, { points: [C, D] }, { points: [D, off(A, -0.85, -0.85)] }]
    expect((await refused('reverse.network.create', { curves: loop })).message).toMatch(/2 curve ends meet no other/)
    const made = await run<Made & { closed?: { mm: number; on: string }[] }>('reverse.network.create', { name: 'Closed', curves: loop, close: 1.5 })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.closed?.length).toBe(1)
    expect(made.closed![0].on).toBe('end')
    expect(made.closed![0].mm).toBeGreaterThan(1)
    expect(made.closed![0].mm).toBeLessThan(1.5)
    expect(made.patches?.length).toBe(1)
    expect((await refused('reverse.network.create', { curves: loop, close: 6 })).code).toBe('invalid_input')
  })

  it('holds a node a corner through nodes, and lets it go back to the rule', async () => {
    // The flat diamond: its side corners turn about 23°, under the rule.
    const at = { W: P(20, 40), S: P(50, 34), E: P(80, 40), N: P(50, 46) }
    const loop = [{ points: ['W', 'S'] }, { points: ['S', 'E'] }, { points: ['E', 'N'] }, { points: ['N', 'W'] }]
    const made = await run<Made>('reverse.network.create', {
      name: 'Held',
      nodes: [{ name: 'W', at: at.W }, { name: 'S', at: at.S, corner: true }, { name: 'E', at: at.E }, { name: 'N', at: at.N, corner: true }],
      curves: loop,
      fill: 'all',
    })
    expect(made.result?.status, made.result?.message).toBe('ok')
    expect(made.patches?.length).toBe(1)
    let read = await run<Omit<Read, 'nodes'> & { nodes: { id: number; corner?: boolean }[] }>('reverse.network.read', { feature: 'Held' })
    expect(read.cells.map((c) => c.sides)).toEqual([4])
    expect(read.nodes.filter((n) => n.corner === true).map((n) => n.id).sort()).toEqual([made.names!.S, made.names!.N].sort())
    // Back to the rule, checked: two sides again, nothing changed.
    const back = await run<Checked>('reverse.network.edit', { feature: 'Held', nodes: [{ node: made.names!.S, corner: null }, { node: made.names!.N, corner: null }], check: true })
    expect(back.cells[0].refused).toMatch(/two sides/)
    read = await run<Omit<Read, 'nodes'> & { nodes: { id: number; corner?: boolean }[] }>('reverse.network.read', { feature: 'Held' })
    expect(read.nodes.filter((n) => n.corner === true).length).toBe(2)
    // A node given with nothing to do, or with a point too, is refused.
    expect((await refused('reverse.network.edit', { feature: 'Held', nodes: [{ node: made.names!.S }] })).message).toMatch(/neither a name nor corner/)
    expect((await refused('reverse.network.edit', { feature: 'Held', nodes: [{ node: made.names!.S, at: at.S, corner: true }] })).message).toMatch(/at or node, not both/)
  })
})
