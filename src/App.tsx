import { lazy, Suspense, useEffect, useState } from 'react'
import { BootScreen } from './screens/BootScreen'
import { useDeviceStore } from './store/useDeviceStore'
import { hardwareService } from './services/hardwareService'
import { connect, standalone } from './services/connection'
import { stopAssistant } from './services/assistantService'

const HomeScreen = lazy(() => import('./screens/HomeScreen').then(m => ({ default: m.HomeScreen })))
const DeveloperPanel = import.meta.env.DEV
  ? lazy(() => import('./components/controls/DeveloperPanel').then(m => ({ default: m.DeveloperPanel })))
  : null

export default function App() {
  const preview = useDeviceStore(s => s.preview)
  const [viewport, setViewport] = useState([innerWidth, innerHeight])
  useEffect(() => {
    const unsubscribe = standalone ? hardwareService.subscribe(hardware => useDeviceStore.setState({ hardware })) : connect()
    const resize = () => setViewport([innerWidth, innerHeight])
    window.addEventListener('resize', resize)
    window.addEventListener('pagehide', stopAssistant)
    return () => {
      window.removeEventListener('resize', resize)
      window.removeEventListener('pagehide', stopAssistant)
      unsubscribe()
      stopAssistant()
    }
  }, [])
  const [width, height] = preview.split('x').map(Number)
  const frame = import.meta.env.DEV && preview !== 'fullscreen'
    ? { width, height, transform: 'scale(' + Math.min(1, viewport[0] / width, viewport[1] / height) + ')' }
    : undefined
  return (
    <div className="stage" data-preview={!!frame}>
      <div className="device" style={frame}>
        <Suspense fallback={<BootScreen />}><HomeScreen /></Suspense>
      </div>
      {DeveloperPanel && <Suspense><DeveloperPanel /></Suspense>}
    </div>
  )
}
