// SPDX-License-Identifier: AGPL-3.0-only
// A strip's span count set without moving another's (stripSpanKeys): the
// fit reads each strip's count from the key of its lowest-id keyed curve,
// so a key on a curve two strips list — a T-node's through-curve — is read
// by both. Setting one strip at a T-node used to key it by its lowest curve
// and clear the rest, and its neighbour changed with it; here the
// neighbour keeps its count, and a strip with no curve of its own is
// refused by name.
import { describe, expect, it } from 'vitest'
import { stripSpanKeys } from '../state/reNetworkDraft'

/** What the fit reads (networkFit): the lowest-id keyed curve's count. */
const read = (keys: Record<string, number>, curves: readonly number[]) => [...curves].sort((a, b) => a - b).map((c) => keys[String(c)]).find((x) => x !== undefined)

// A T-node: strip 0 runs along the big patch, its composite side curves 3
// and 4 and its far side 9; strips 1 and 2 are the two small patches', each
// listing one piece (3, 4) and its own far side (7, 8).
const T = [
  [3, 4, 9],
  [3, 7],
  [4, 8],
]

describe('strip span keys', () => {
  it('sets a T-node strip without moving its neighbours', () => {
    // Strip 1 keyed on the shared piece 3, which strip 0 reads too.
    const keys = { '3': 5 }
    expect(T.map((c) => read(keys, c))).toEqual([5, 5, undefined])
    const out = stripSpanKeys(keys, T, 0, 8)
    if ('refused' in out) throw new Error(out.refused)
    // Strip 0 at 8, keyed on its own curve 9; strip 1 kept at 5 on its own 7.
    expect(T.map((c) => read(out.spans, c))).toEqual([8, 5, undefined])
    expect(out.spans).toEqual({ '9': 8, '7': 5 })
  })

  it('sets the small strip without touching the big one, and goes back to Auto', () => {
    const set = stripSpanKeys({ '9': 12 }, T, 1, 4)
    if ('refused' in set) throw new Error(set.refused)
    expect(T.map((c) => read(set.spans, c))).toEqual([12, 4, undefined])
    const auto = stripSpanKeys(set.spans, T, 1, null)
    if ('refused' in auto) throw new Error(auto.refused)
    expect(T.map((c) => read(auto.spans, c))).toEqual([12, undefined, undefined])
  })

  it('refuses a strip with no curve of its own, and an index past the strips', () => {
    const shared = [
      [1, 2],
      [1, 5],
      [2, 6],
    ]
    const out = stripSpanKeys({}, shared, 0, 6)
    expect('refused' in out && out.refused).toMatch(/strip 0 has no curve of its own.*strips 1, 2/)
    expect('refused' in stripSpanKeys({}, T, 3, 6) && 'refused').toBe('refused')
  })

  it('keys a strip whose neighbour was read through a shared key on its own curve', () => {
    // Strip 2 read 6 from piece 4, which strip 0 also lists; setting strip
    // 0 clears 4, so strip 2 is keyed again on 8.
    const out = stripSpanKeys({ '4': 6 }, T, 0, 10)
    if ('refused' in out) throw new Error(out.refused)
    expect(T.map((c) => read(out.spans, c))).toEqual([10, undefined, 6])
  })
})
