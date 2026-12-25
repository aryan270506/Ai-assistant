import { create } from 'zustand'
import { useDeviceStore as store } from '../store/useDeviceStore'
import { modes, type Mode } from '../types/device'
import { audioService } from './audioService'
import { touch } from '../components/sphere/dynamics'

export const standalone = import.meta.env.DEV && new URLSearchParams(location.search).get('standalone') === '1'
export type SpeakerMode = 'off' | 'owner' | 'active'
export interface Preferences {
  mic: boolean; sensitivity: number; wake: number; input: number | null; output: number | null
  voice: string; voice_en: string; voice_hi: string; voice_mr: string
  speed: number; speed_en: number; speed_hi: number; speed_mr: number
  volume: number; detect: boolean; timeout: number
  language: string; greeting: boolean; memory: boolean; research: boolean; camera: boolean; city: string
  noise_suppression: boolean; echo_cancellation: boolean
  speaker_mode: SpeakerMode; speaker_threshold: number
  allow_natural_interrupt: boolean; interrupt_sensitivity: number
  diagnostics: boolean
}
export interface VoiceItem {
  id: string; lang: string; label: string; online: boolean; fallback: boolean
}
export interface SpeakerStatus {
  available: boolean; enrolled: boolean
  meta: { samples?: number; createdAt?: number; languages?: string[]; consistency?: number }
  activeLocked: boolean; lastScore: number; lastStatus: string; threshold: number
  capturing?: boolean; completed?: boolean; samplesCollected?: number; target?: number
  testMatched?: boolean; testScore?: number; testStatus?: string
}
export interface AudioDiagnostics {
  rawRms?: number; cleanRms?: number; noiseDb?: number; snrDb?: number; calibrated?: boolean
  vad?: number; aecActive?: boolean; doubleTalk?: boolean; echoCorr?: number; echoDelayMs?: number
  speakerScore?: number; speakerStatus?: string; speakerEnrolled?: boolean; activeSpeakerLocked?: boolean
  wakeScore?: number; detectedLang?: string; sttModel?: string; sttMs?: number | null; sttConf?: number
  sampleRate?: number; interruptDecision?: string; interruptReason?: string; interruptMs?: number | null
  ttsVoice?: string; ttsMs?: number | null; firstAudioMs?: number | null; firstTokenMs?: number | null
  wakeMs?: number | null; audioQueue?: number; underruns?: number; cpu?: number; ram?: number; profile?: string
  turnState?: string; lastIntent?: string; backchannelsIgnored?: number; interruptsConfirmed?: number
  echoRejected?: number; pausedPhrases?: number; lastBargeInMs?: number | null
}
export interface AgentCheck { name: string; passed: boolean; detail: string }
export interface AgentDiff { file: string; action: string; core: boolean; diff: string }
export interface AgentProposal {
  id: string; createdAt: number; goal: string; summary: string; rationale: string
  migrationNote: string; coreRuntime: boolean; status: string
  securityViolations: string[]; files: string[]; diffs: AgentDiff[]
  verification: { mode: string; passed: boolean; durationMs: number; checks: AgentCheck[] } | null
  backupId: string | null
}
export interface AgentHistoryEntry {
  proposalId: string; backupId: string; summary: string; files: string[]
  status: string; appliedAt: number; rolledBackAt: number | null
}
export interface AgentStatus {
  running?:boolean; message?:string; review?:string; supervised?:boolean
  proposals: AgentProposal[]; history: AgentHistoryEntry[]; isolationMode: string
}
export interface AgentRepoInfo {
  gitRepo: boolean; isolationMode: string; totalSourceLines: number
  backendModules: { path: string; lines: number; core: boolean }[]
  frontendModules: { path: string; lines: number; core: boolean }[]
  tests: { path: string; lines: number }[]
  pythonDeps: string[]; jsDeps: string[]; backupsCount: number
}
type HardwareStatus = {
  system: string; cpu?: number; ram?: number; ramGB?: number; processMB?: number
  network?: boolean; battery?: number | null; charging: boolean; simulation: boolean
  devices: { id:number; name:string; input:boolean; output:boolean }[]
  serial: string[]; sensors: Record<string,unknown>
}
type Snapshot = {
  state: Mode; loaded:boolean; settings:Preferences; micLive:boolean; micError:string
  hardware:HardwareStatus; providers:Record<string,string>; voices:Record<string,string>
  voiceCatalog?:VoiceItem[]; speedPresets?:Record<string,number>; selectedVoices?:Record<string,string>
  speaker?:SpeakerStatus; deviceProfile?:string; sttModel?:string; agent?:AgentStatus
  version:string; languages:Record<string,string>; verified:boolean; wakePhrase:string
  speechMs:number|null; firstMs:number|null; ttsMs?:number|null; sttMs?:number|null
  transcript:string; response:string; sources:Source[]; notices:string[]
}
type Source = {title:string; url:string; date:string}
type Session = {
  info?:Snapshot; connected:boolean; transcript:string; response:string; sources:Source[]
  notice:string; timer:number; problem:string; progress:string; cameraPrompt:string; deletion:string
  diagnostics?:AudioDiagnostics; speakerStatus?:SpeakerStatus
  agentStatus?:AgentStatus; agentRepo?:AgentRepoInfo
}
const empty: Session = {
  connected:false, transcript:'', response:'', sources:[], notice:'', timer:0, problem:'',
  progress:'', cameraPrompt:'', deletion:'', info:undefined, diagnostics:undefined, speakerStatus:undefined,
  agentStatus:undefined, agentRepo:undefined,
}
export const useSession = create<Session>(()=>empty)
export const spectrum = { energy:0, bands:new Float32Array(8), updated:0, source:'' }
let socket: WebSocket | undefined
let serial = 0
let currentRequest = ''
export function send(type:string, data:Record<string,unknown>={}) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type,id:crypto.randomUUID(),...data}))
}
export function configure(patch:Partial<Preferences>) {
  send('configure',{patch,confirm:true})
}

function mode(state:Mode) {
  if (!modes.includes(state)) return
  audioService.stop()
  store.setState({mode:state,simulated:false,pending:false,error:''})
}

function receive(msg: { type:string; seq:number; requestId:string; payload:Record<string,unknown> }) {
  if (!Number.isSafeInteger(msg.seq) || msg.seq<=serial || typeof msg.requestId!=='string' || !msg.payload) return
  serial = msg.seq
  if (['transcript.final','assistant.ready','session.cleared','wake.detected'].includes(msg.type)) currentRequest=msg.requestId
  if (/^(audio|response|research|speech)\./.test(msg.type) && msg.type !== 'audio.diagnostics' && currentRequest && msg.requestId!==currentRequest) return
  const p = msg.payload
  const set = useSession.setState
  const info = useSession.getState().info
  const text = typeof p.text === 'string' ? p.text : ''
  switch (msg.type) {
    case 'assistant.ready': {
      const view = p as unknown as Snapshot
      if (!view.settings || !view.hardware || !modes.includes(view.state)) return
      set({connected:true,info:view,problem:'', transcript:view.transcript,response:view.response,
        sources:view.sources,notice:view.notices.at(-1) || '', speakerStatus: view.speaker, agentStatus: view.agent})
      mode(view.state)
      break
    }
    case 'assistant.state':
      mode(p.state as Mode)
      if (p.state!=='researching') set({progress:''})
      break
    case 'wake.detected': touch.pulse=1; break
    case 'audio.level':
      if (Array.isArray(p.bands) && p.bands.length===8 && p.bands.every(Number.isFinite)
          && typeof p.energy==='number' && p.source===store.getState().mode) {
        spectrum.energy=p.energy
        spectrum.bands.set(p.bands)
        spectrum.source=String(p.source)
        spectrum.updated=performance.now()
      }
      break
    case 'audio.diagnostics':
      set({diagnostics: p as AudioDiagnostics})
      break
    case 'speaker.status':
      set({speakerStatus: p as unknown as SpeakerStatus})
      break
    case 'agent.status':
      set({agentStatus: p as unknown as AgentStatus})
      break
    case 'agent.inspected':
      set({agentRepo: p as unknown as AgentRepoInfo})
      break
    case 'transcript.partial': set({transcript:text}); break
    case 'transcript.final': set({transcript:text,response:'',sources:[],problem:'',progress:''}); break
    case 'response.delta': set(s=>({response:s.response+text})); break
    case 'response.complete': set({response:text,progress:'',info:info?{...info,firstMs:Number(p.firstMs)}:undefined}); break
    case 'speech.started': if(info) set({info:{...info,speechMs:Number(p.latencyMs),ttsMs:p.ttsMs!=null?Number(p.ttsMs):info.ttsMs}});break
    case 'research.progress': set({progress:String(p.message)}); break
    case 'research.results': set({sources:p.sources as Source[]}); break
    case 'camera.requested': set({cameraPrompt:String(p.prompt)}); break
    case 'confirmation.required': set({deletion:String(p.action)}); break
    case 'assistant.error': set({problem:String(p.message)}); break
    case 'session.cleared': set({agentRepo:undefined,agentStatus:undefined,response:'',transcript:'',sources:[],cameraPrompt:'',deletion:'',notice:''}); break
    case 'timer.updated':
      if (Array.isArray(p.tasks)) set({timer:(p.tasks.find(t=>t.kind==='timers')?.due||0)*1000})
      break
    case 'reminder.triggered': set({notice:text}); break
    case 'providers.status': if (info) set({info:{...info,providers:p.providers as Snapshot['providers']}}); break
    case 'hardware.status': if (info) set({info:{...info,hardware:p as HardwareStatus}}); break
  }
}

export function connect() {
  let disposed=false, retry=400, last=Date.now(), timer=0
  const port = Number(import.meta.env.VITE_BACKEND_PORT || 8000)
  function open() {
    const ws = new WebSocket('ws://127.0.0.1:'+port+'/ws/assistant')
    socket=ws
    ws.onopen=()=>{ serial=0; last=Date.now() }
    ws.onmessage=e=>{
      if (disposed || socket!==ws) return
      try {
        receive(JSON.parse(e.data))
        last=Date.now()
        retry=400
      } catch { ws.close() }
    }
    ws.onclose=()=>{
      if (disposed || socket!==ws) return
      useSession.setState(empty)
      mode('offline')
      timer=window.setTimeout(open,retry)
      retry=Math.min(retry*2,10000)
    }
  }
  open()
  const heartbeat=window.setInterval(()=>{
    if (Date.now()-last>26000) socket?.close()
    else send('ping')
  },10000)
  return ()=>{
    disposed=true
    clearInterval(heartbeat)
    clearTimeout(timer)
    socket?.close()
    socket=undefined
  }
}
