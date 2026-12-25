import { Camera, Mic, Settings, Square, X } from 'lucide-react'
import { motion } from 'framer-motion'
import { useAssistantState } from '../../hooks/useAssistantState'
import { standalone, useSession } from '../../services/connection'
import { toggleMicrophone } from '../../services/assistantService'

export type Panel = 'camera' | 'settings'

export function Dock({ open }: { open: (panel: Panel) => void }) {
  const { mode, pending, simulated } = useAssistantState()
  const info = useSession(s=>s.info)
  const live = mode === 'listening' && !simulated
  return (
    <footer className="dock flex items-center justify-center">
      <motion.button whileTap={{ scale: 0.91 }} aria-label="Camera" onClick={() => open('camera')}>
        <Camera />
      </motion.button>
      {standalone ? <motion.button className="microphone" whileTap={{ scale: 0.92 }}
        aria-label={live ? 'Stop listening' : pending ? 'Cancel microphone' : 'Start listening'}
        aria-pressed={live} onClick={toggleMicrophone}>
        {live ? <Square fill="currentColor" /> : pending ? <X /> : <Mic />}
      </motion.button> : <span className="device-state">
        <i className={info?.micLive?'live':''}/>
        {!info?'Disconnected':info.micLive?'Mic on':info.settings.mic?(info.micError?'Mic unavailable':'Starting mic'):'Mic off'}
      </span>}
      <motion.button whileTap={{ scale: 0.91 }} aria-label="Settings"  onClick={() => open('settings')}>
        <Settings />
      </motion.button>
    </footer>
  )
}
