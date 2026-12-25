export const modes = ['idle', 'listening', 'thinking', 'speaking', 'sleeping', 'error',
  'booting', 'wake_detected', 'transcribing', 'researching', 'interrupted', 'camera_active', 'success', 'offline'] as const
export type Mode = typeof modes[number]
export type Quality = 'adaptive' | 'high' | 'low'
export type Preview = 'fullscreen' | '1024x600' | '800x480' | '1280x720'

export interface Hardware {
  battery: number
  charging: boolean
  wifi: boolean
  bluetooth: boolean
  temperatureC: number
  humidity: number
  gps: boolean
}
