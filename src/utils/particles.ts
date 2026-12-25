// A seeded, uniform solid-angle sample. Independent directions allow any prefix
// of the cloud to remain spherical when the adaptive draw range changes.
export function makeCloud(count: number) {
  let seed = 47381
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
  const position = new Float32Array(count * 3)
  const seeds = new Float32Array(count * 4)
  for (let i = 0; i < count; i++) {
    const y = 2 * random() - 1
    const azimuth = 2 * Math.PI * random()
    const radius = 0.39 + 0.60 * Math.pow(random(), 0.49) + (random() < 0.045 ? 0.09 : 0)
    const ring = radius * Math.sqrt(1 - y * y)
    position[3 * i] = ring * Math.cos(azimuth)
    position[3 * i + 1] = radius * y
    position[3 * i + 2] = ring * Math.sin(azimuth)
    seeds[i * 4] = 2 * Math.PI * random()
    seeds[i * 4 + 1] = random()
    seeds[i * 4 + 2] = random()
    seeds[i * 4 + 3] = Math.floor(random() * 8)
  }
  return { position, seeds }
}
