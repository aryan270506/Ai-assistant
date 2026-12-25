type Listener = (energy: number, levels: Float32Array) => void
const listeners = new Set<Listener>()

export function subscribeToVoice(listener: Listener) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

// Reuse the sphere's smoothed audio samples without another capture or render loop.
export function publishVoice(energy: number, levels: Float32Array) {
  for (const listener of listeners) listener(energy, levels)
}
