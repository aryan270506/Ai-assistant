import { useDeviceStore } from '../../store/useDeviceStore'
import type { useAudioAnalyzer } from '../../hooks/useAudioAnalyzer'
import { smooth } from '../../utils/signal'

export const metrics = { fps: 0, count: 0, renderer: '' }
export const touch = { pulse: 0 }
// Leave drawing room beyond the idle cloud without changing its apparent size.
export const canvasRatio = 2.1

export function createDynamics() {
  return {
    time: 0, spin: 0, speed: 1, rotation: 1, energy: 0, motion: 1,
    listening: 0, speaking: 0, thinking: 0, sleeping: 0, error: 0,
    success: 0, offline: 0, research: 0, scan: 0, frames: 0, elapsed: 0, slowSeconds: 0, headroom: 0, fraction: 1,
  }
}

export function advance(d: ReturnType<typeof createDynamics>, audio: ReturnType<typeof useAudioAnalyzer>, delta: number) {
  const { mode, tuning, simulated } = useDeviceStore.getState()
  const dt = Math.min(delta, 0.12)
  for (const state of ['listening', 'speaking', 'thinking', 'sleeping', 'error'] as const) {
    d[state] = smooth(d[state], +(mode === state), dt, 4)
  }
  if (mode === 'transcribing') d.thinking = smooth(d.thinking, 0.55, dt, 6)
  d.research = smooth(d.research, +(mode === 'researching'), dt, 5)
  d.scan = smooth(d.scan, +(mode === 'camera_active'), dt, 5)
  d.success = smooth(d.success, +(mode === 'success'), dt, 6)
  d.offline = smooth(d.offline, +(mode === 'offline'), dt, 5)
  d.speed = smooth(d.speed, 1 - d.sleeping * 0.92 + d.thinking * 0.52, dt, 5)
  d.motion = smooth(d.motion, tuning.intensity, dt, 6)
  d.rotation = smooth(d.rotation, tuning.rotation, dt, 5)
  d.time += dt * d.speed
  d.spin += dt * (0.103 + d.research * 0.36 + d.thinking * 0.22 + d.listening * 0.036) * d.speed * d.rotation
  d.energy = audio.sample(dt, d.time, mode, simulated, tuning)
  touch.pulse *= Math.exp(-2.4 * dt)

  d.elapsed += delta
  d.frames++
  if (d.elapsed >= 1) {
    metrics.fps = Math.round(d.frames / d.elapsed)
    if (mode !== 'sleeping' && d.sleeping < 0.05 && delta < 0.25 && !document.hidden && tuning.quality === 'adaptive') {
      d.slowSeconds = metrics.fps < 28 ? d.slowSeconds + 1 : 0
      d.headroom = metrics.fps > 48 ? d.headroom + 1 : 0
      if (d.slowSeconds >= 3) {
        d.fraction = Math.max(0.5, d.fraction - 0.125)
        d.slowSeconds = 0
      } else if (d.headroom >= 6) {
        d.fraction = Math.min(1, d.fraction + 0.125)
        d.headroom = 0
      }
    } else {
      d.slowSeconds = d.headroom = 0
    }
    d.elapsed = d.frames = 0
  }
  const fraction = tuning.quality === 'low' ? 0.6 : tuning.quality === 'high' ? 1 : d.fraction
  metrics.count = Math.round(tuning.count * fraction)
  return tuning
}
