import { useDeviceStore } from '../store/useDeviceStore'

const messages = {
  booting:'Starting UniVerse…', wake_detected:'I’m here', transcribing:'Transcribing…',
  researching:'Researching…', interrupted:'Paused', camera_active:'Camera active',
  success:'Done', offline:'Offline',
  idle: 'How can I help you?', listening: 'Listening…', thinking: 'Thinking…',
  speaking: 'Speaking…', sleeping: 'Say “Hello UniVerse”', error: 'Something went wrong',
}

export function useAssistantState() {
  const mode = useDeviceStore(s => s.mode)
  const pending = useDeviceStore(s => s.pending)
  const error = useDeviceStore(s => s.error)
  const simulated = useDeviceStore(s => s.simulated)
  return {
    mode, pending, simulated,
    message: pending ? 'Allow microphone access…' : error || messages[mode],
  }
}
