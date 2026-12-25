import { test } from 'node:test'
import assert from 'node:assert/strict'
import { makeCloud } from '../src/utils/particles.ts'
import { readBands, smooth, voiceLevel } from '../src/utils/signal.ts'

test('adaptive point ranges stay centered and preserve the same particles', () => {
  const { position, seeds } = makeCloud(3500)
  assert.equal(position.length, 10500)
  assert.deepEqual(makeCloud(1750).position, position.subarray(0, 5250))
  const phases = new Set()
  const counts = Array(8).fill(0)
  const center = [0, 0, 0]
  for (let i = 0; i < 3500; i++) {
    const point = position.subarray(i * 3, i * 3 + 3)
    const r = Math.hypot(...point)
    assert.ok(r >= 0.39 && r < 1.081)
    point.forEach((x, j) => { center[j] += x / 3500 })
    phases.add(seeds[i * 4])
    counts[seeds[i * 4 + 3]]++
  }
  assert.ok(phases.size > 3490)
  assert.ok(counts.every(x => x > 350 && x < 525))
  assert.ok(center.every(x => Math.abs(x) < 0.025))
})

test('RMS gate, sensitivity, amplitude and band separation', () => {
  const samples = new Float32Array(2048)
  assert.equal(voiceLevel(samples.fill(0.005), 1), 0)
  const quiet = voiceLevel(samples.fill(0.02), 1)
  assert.ok(quiet > 0 && voiceLevel(samples, 2) > quiet)
  assert.ok(voiceLevel(samples.fill(0.4), 1) > 0.98)
  const fft = new Uint8Array(1024)
  const output = new Float32Array(8)
  fft[3] = 255
  fft[200] = 128
  readBands(fft, 48000 / 2048, output)
  assert.equal(output[0], 1)
  assert.ok(output[6] > 0.5)
  assert.equal(output[3], 0)
})

test('smoothing is consistent at 30 and 60 FPS and settles after a voice stops', () => {
  function fade(fps) {
    let value = 1
    for (let i = 0; i < fps; i++) value = smooth(value, 0, 1 / fps, 6)
    return value
  }
  assert.ok(Math.abs(fade(30) - fade(60)) < 1e-9)
  assert.ok(fade(30) < 0.003)
})
