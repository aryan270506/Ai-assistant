import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { useAssistantState } from '../hooks/useAssistantState'
import { StatusBar } from '../components/statusbar/StatusBar'
import { VoiceWave } from '../components/statusbar/VoiceWave'
import { Dock, type Panel } from '../components/controls/Dock'
import { ParticleSphere } from '../components/sphere/ParticleSphere'
import { CameraPreview } from '../components/controls/CameraPreview'
import { SettingsScreen } from './SettingsScreen'
import { SessionResult } from '../components/controls/SessionResult'
import { send, standalone, useSession } from '../services/connection'
import { stopAssistant } from '../services/assistantService'

export function HomeScreen() {
  const [panel, setPanel] = useState<Panel | null>(null)
  const { mode, message } = useAssistantState()
  const hasVoiceMeter = mode === 'listening' || mode === 'speaking'
  const {cameraPrompt,deletion,info}=useSession()
  const connected = useSession(s=>s.connected)
  useEffect(()=>{
    if (!connected) return
    const frame = requestAnimationFrame(()=>send('ui.ready'))
    return ()=>cancelAnimationFrame(frame)
  },[connected])
  const needsProfile = info?.settings.speaker_mode==='owner' && !info.speaker?.enrolled && info.settings.mic
  const prompt = needsProfile && (mode==='sleeping' || mode==='idle') ? 'Register your voice in Settings' : mode==='sleeping' && info ? 'Say “'+(info.wakePhrase==='hello universe'?'Hello UniVerse':info.wakePhrase)+'”' : message
  const show = panel || (deletion?'settings':cameraPrompt?'camera':null)
  const close = () => {
    if (show==='camera') send('camera.close')
    useSession.setState({cameraPrompt:'',deletion:'',problem:''})
    setPanel(null)
  }
  return (
    <main className="home" data-mode={mode}>
      <StatusBar />
      <ParticleSphere />
      <div className="prompt" role="status">
        <motion.div key={prompt} className={hasVoiceMeter ? 'voice-label' : undefined}
          initial={{ opacity: 0, y: 3 }} animate={{ opacity: 1, y: 0 }}>
          {hasVoiceMeter && <VoiceWave />}
          {prompt}
        </motion.div>
      </div>
      {!standalone && <SessionResult/>}
      <Dock open={next => { if(standalone) stopAssistant(); setPanel(next) }} />
      {show === 'settings' && <SettingsScreen close={close} />}
      {show === 'camera' && <CameraPreview close={close} />}
    </main>
  )
}
