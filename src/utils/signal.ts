export const bands = 8

export function voiceLevel(samples: Float32Array, sensitivity: number) {
  let energy = 0
  for (const sample of samples) energy += sample * sample
  const rms = Math.sqrt(energy / samples.length)
  return 1 - Math.exp(-Math.max(0, rms * sensitivity - 0.007) * 12)
}

export function smooth(current: number, goal: number, dt: number, rate: number) {
  return current + (goal - current) * (1 - Math.exp(-dt * rate))
}

export function readBands(spectrum: Uint8Array, binHz: number, output: Float32Array) {
  let start = 1
  for (let i = 0; i < bands; i++) {
    const end = Math.min(spectrum.length, Math.max(start + 1, Math.round(75 * 2 ** (0.88 * (i + 1)) / binHz)))
    let peak = 0
    for (let k = start; k < end; k++) peak = Math.max(peak, spectrum[k])
    output[i] = peak / 255
    start = end
  }
}
