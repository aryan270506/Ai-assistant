import { useDeviceStore as store } from '../store/useDeviceStore'
import type { Mode } from '../types/device'
import { audioService } from './audioService'

let request = 0
let recovery: number | undefined

function transition(mode: Mode, simulated = false, error = '') {
  clearTimeout(recovery)
  audioService.stop()
  request++
  store.setState({ mode, simulated, error, pending: false })
  if (mode === 'error') recovery = window.setTimeout(() => transition('idle'), 3200)
}

export function stopAssistant() {
  transition('idle')
}

export function simulate(mode: Mode) {
  if (import.meta.env.DEV) transition(mode, true)
}

export async function toggleMicrophone() {
  const { mode, pending, simulated } = store.getState()
  stopAssistant()
  if (pending || (mode === 'listening' && !simulated)) return
  const id = request
  store.setState({ pending: true })
  try {
    await audioService.listen(() => {
      if (id === request) transition('error', false, 'Microphone disconnected')
    })
    if (id === request) store.setState({ mode: 'listening', pending: false })
  } catch (error) {
    if (id !== request) return
    const denied = error instanceof DOMException && error.name === 'NotAllowedError'
    transition('error', false, denied ? 'Microphone access denied' : 'Microphone unavailable')
  }
}

// Host integration point for a future assistant's encoded local audio response.
export async function playAssistantAudio(data: ArrayBuffer) {
  transition('speaking')
  const id = request
  try {
    await audioService.play(data, () => { if (id === request) stopAssistant() })
  } catch {
    if (id === request) transition('error', false, 'Audio unavailable')
  }
}
