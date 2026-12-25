import { useMemo } from 'react'
import { audioService } from '../services/audioService'
import { spectrum, standalone } from '../services/connection'
import { publishVoice } from '../services/voiceMeter'
import { bands, smooth } from '../utils/signal'
import type { Mode } from '../types/device'
import type { Tuning } from '../store/useDeviceStore'

function createAnalyzer() {
  const raw = new Float32Array(bands)
  const levels = new Float32Array(bands)
  let level = 0
  return {
    levels,
    sample(dt: number, time: number, mode: Mode, simulated: boolean, tuning: Tuning) {
      let target = 0
      if (import.meta.env.DEV && simulated && (mode === 'speaking' || mode === 'listening')) {
        target = tuning.amplitude * (0.55 + 0.25 * Math.sin(time * 6) + 0.2 * Math.sin(time * 14))
        for (let i = 0; i < bands; i++) raw[i] = 0.55 + 0.45 * Math.sin(time * (4 + i) + i)
      } else if (mode === 'listening' || mode === 'speaking') {
        if (standalone) target = audioService.read(mode === 'listening' ? tuning.sensitivity : 1, raw)
        else if (spectrum.source === mode && performance.now() - spectrum.updated < 180) {
          raw.set(spectrum.bands)
          target = spectrum.energy
        }
      }
      level = smooth(level, target, dt, target > level ? 24 : 6)
      for (let i = 0; i < bands; i++) levels[i] = smooth(levels[i], raw[i] * target, dt, 12)
      if (mode === 'listening' || mode === 'speaking') publishVoice(level, levels)
      return level
    },
  }
}

export function useAudioAnalyzer() {
  return useMemo(() => createAnalyzer(), [])
}
