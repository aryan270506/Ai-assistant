import { useEffect, useRef, useState } from 'react'
import { Camera } from 'lucide-react'
import { send, standalone, useSession } from '../../services/connection'
import { Sheet } from '../common/Sheet'

export function CameraPreview({ close }: { close: () => void }) {
  const {info,cameraPrompt}=useSession()
  const video = useRef<HTMLVideoElement>(null)
  const [status, setStatus] = useState('Local preview only')
  useEffect(() => {
    const element = video.current!
    return () => {
      const stream = element.srcObject as MediaStream | null
      stream?.getTracks().forEach(track => track.stop())
      element.srcObject = null
    }
  }, [])

  useEffect(() => {
    if (status) return
    const release = () => {
      const el = video.current
      if (!el) return
      const stream = el.srcObject as MediaStream | null
      stream?.getTracks().forEach(track=>track.stop())
      el.srcObject=null
      setStatus('Preview ended')
      send('camera.close')
    }
    const expired = !standalone && (!info?.verified || !info.settings.camera)
    const id=window.setTimeout(release,expired || document.hidden ? 0 : 60000)
    const visibility=()=>{ if (document.hidden) release() }
    document.addEventListener('visibilitychange',visibility)
    return ()=>{clearTimeout(id);document.removeEventListener('visibilitychange',visibility)}
  },[status,info?.verified,info?.settings.camera])

  async function start() {
    if(!standalone) send('camera.open')
    setStatus('Requesting access…')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      if (!video.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      video.current.srcObject = stream
      setStatus('')
    } catch { send('camera.close'); setStatus('Camera unavailable or access denied') }
  }
  function analyze() {
    const el=video.current
    if(!el?.videoWidth || !window.confirm('Send this single camera frame to Gemini for analysis?')) return
    const canvas=document.createElement('canvas')
    canvas.width=Math.min(el.videoWidth,1080)
    canvas.height=Math.round(canvas.width*el.videoHeight/el.videoWidth)
    canvas.getContext('2d')!.drawImage(el,0,0,canvas.width,canvas.height)
    send('camera.analyze',{text:cameraPrompt||'Describe the scene and read any visible text.', image:canvas.toDataURL('image/jpeg',0.8).split(',')[1],confirm:true})
    close()
  }
  return (
    <Sheet title="Camera" close={close}>
      <video ref={video} hidden={!!status} autoPlay muted playsInline className="w-full max-h-[48dvh] rounded-xl" />
      {!status && <div className="setting"><span className="text-cyan-200">Camera active</span>
        {!standalone && <button className="primary" onClick={analyze}>Send frame to Gemini</button>}
      </div>}
      {status && <div className="flex flex-col items-center gap-4 py-5 text-zinc-400">
        <Camera size={38} strokeWidth={1.5} />
        <p role="status">{status}</p>
        {!standalone && (!info?.verified || !info.settings.camera) ?
          <p>Unlock and enable camera access in Settings.</p> :
          <button className="primary" onClick={start} disabled={status.startsWith('Requesting')}>Start preview</button>}
      </div>}
    </Sheet>
  )
}
