import { useEffect, useState } from 'react'
import { Bluetooth, BluetoothOff, Wifi, WifiOff, Zap } from 'lucide-react'
import { useSession } from '../../services/connection'
import { useDeviceStore } from '../../store/useDeviceStore'

const dateFormat = new Intl.DateTimeFormat('en-US', { weekday: 'long', month: 'long', day: 'numeric' })

export function StatusBar() {
  const [now, setNow] = useState(() => new Date())
  const mock = useDeviceStore(s => s.hardware)
  const real = useSession(s=>s.info?.hardware)
  const device = mock || (real ? { ...real, wifi:real.network, bluetooth:false } : undefined)
  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])
  const WifiIcon = device?.wifi ? Wifi : WifiOff
  const BluetoothIcon = device?.bluetooth ? Bluetooth : BluetoothOff
  return (
    <header className="status-bar flex items-start justify-between">
      <time dateTime={now.toISOString()}>
        <div className="time">{now.getHours() % 12 || 12}:{String(now.getMinutes()).padStart(2, '0')}
          <span>{now.getHours() < 12 ? 'AM' : 'PM'}</span>
        </div>
        <div className="date">{dateFormat.format(now)}</div>
      </time>
      {device && (
        <div className="indicators flex items-center">
          <WifiIcon aria-label={device.wifi ? 'Wi-Fi connected' : 'Wi-Fi offline'} />
          {mock && <BluetoothIcon aria-label={device.bluetooth ? 'Bluetooth on' : 'Bluetooth off'} />}
          {device.battery!=null && <div className="battery flex items-center">
            <svg viewBox="0 0 30 16" aria-label={device.charging ? 'Charging' : 'Battery'}>
              <rect x="1" y="1" width="25" height="14" rx="4" fill="none" stroke="currentColor" strokeWidth="1.5" />
              <rect x="3.3" y="3.3" width={20.4 * device.battery / 100} height="9.4" rx="1.8" fill="currentColor" />
              <path d="M28 5.5q3 2.5 0 5z" fill="currentColor"/>
            </svg>
            {device.charging && <Zap size={15} />}
            {device.battery}%
          </div>}
        </div>
      )}
    </header>
  )
}
