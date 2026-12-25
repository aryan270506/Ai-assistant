import type { Hardware } from '../types/device'

export interface HardwareService {
  source: string
  subscribe: (notify: (value: Hardware) => void) => () => void
}

// Replace this adapter with a WebSocket subscription when a device is available.
export const hardwareService: HardwareService = {
  source: 'Simulated hardware',
  subscribe(notify) {
    const device = {
      battery: 86, charging: false, wifi: true, bluetooth: true,
      temperatureC: 23, humidity: 46, gps: false,
    }
    notify(device)
    const timer = window.setInterval(() => {
      device.battery += device.charging ? 1 : -1
      if (device.battery <= 20 || device.battery >= 100) device.charging = !device.charging
      device.temperatureC = Math.round(22 + 2 * Math.random())
      device.humidity = Math.round(45 + 4 * Math.random())
      notify({ ...device })
    }, 120000)
    return () => window.clearInterval(timer)
  },
}
