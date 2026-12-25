import { create } from 'zustand'
import type { Hardware, Mode, Preview, Quality } from '../types/device'

export const defaults = {
  count: 3500, size: 1, scale: 1, rotation: 1, intensity: 1,
  sensitivity: 1, amplitude: 0.68, color: '#fafcff',
  quality: 'adaptive' as Quality,
}
export type Tuning = typeof defaults

interface Device {
  mode: Mode
  error: string
  pending: boolean
  simulated: boolean
  hardware?: Hardware
  tuning: Tuning
  tune: (updates: Partial<Tuning>) => void
  preview: Preview
}

export const useDeviceStore = create<Device>((set) => ({
  mode: 'idle', error: '', pending: false, simulated: false,
  tuning: defaults, preview: 'fullscreen',
  tune: (updates) => set(s => ({ tuning: { ...s.tuning, ...updates } })),
}))
