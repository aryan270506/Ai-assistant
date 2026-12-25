import { useState } from 'react'
import { Sheet } from '../components/common/Sheet'
import { useDeviceStore } from '../store/useDeviceStore'
import { configure, send, standalone, useSession, type Preferences, type SpeakerMode } from '../services/connection'
import type { Quality } from '../types/device'

function Controls() {
  const {info,problem,deletion,speakerStatus,agentStatus,agentRepo} = useSession()
  const [code,setCode] = useState('')
  const [confirm,setConfirm] = useState('')
  const [city,setCity] = useState<string|null>(null)
  const [compareLang,setCompareLang] = useState<'en'|'mr'|'hi'>('en')
  const [agentGoal,setAgentGoal] = useState('')
  const [agentMigration,setAgentMigration] = useState(false)
  if (!info) return <p>Waiting for the UniVerse backend.</p>
  const prefs = info.settings
  const hw = info.hardware
  const catalog = info.voiceCatalog || []
  const spk = speakerStatus || info.speaker
  const presets = info.speedPresets || { relaxed:0.95, normal:1.15, fast:1.30, very_fast:1.48 }

  const toggle = (
    key:'mic'|'detect'|'greeting'|'research'|'memory'|'camera'|'noise_suppression'|'echo_cancellation'|'allow_natural_interrupt'|'diagnostics',
    title:string,
    ask=false
  ) =>
    <label className="setting">{title}
      <input type="checkbox" checked={Boolean(prefs[key])} onChange={e=>{
        if (ask && e.target.checked && !window.confirm('Enable '+title.toLowerCase()+' on this device?')) return
        configure({[key]:e.target.checked})
      }}/>
    </label>

  const selectDevice = (key:'input'|'output')=><label className="setting">{key==='input'?'Microphone':'Speaker'}
    <select value={prefs[key]??''} onChange={e=>configure({[key]:e.target.value===''?null:Number(e.target.value)})}>
      <option value="">System default</option>
      {hw.devices.filter(d=>d[key]).map(d=><option value={d.id} key={d.id}>{d.name}</option>)}
    </select></label>

  const range = (key:keyof Preferences,title:string,min:number,max:number,step:number)=>
    <label className="setting">{title} · {String(prefs[key])}
      <input type="range" value={Number(prefs[key])} min={min} max={max} step={step}
        onChange={e=>configure({[key]:Number(e.target.value)})}/>
    </label>

  const voiceSelect = (lang:'en'|'mr'|'hi', label:string) => {
    const key = lang === 'en' ? 'voice_en' : lang === 'mr' ? 'voice_mr' : 'voice_hi'
    const options = catalog.filter(v => v.lang === lang)
    return (
      <div className="setting">
        <span>{label}</span>
        <div className="flex gap-2 items-center">
          <select value={prefs[key]} onChange={e=>configure({[key]:e.target.value})}>
            <option value="auto">Automatic</option>
            {options.map(v=><option key={v.id} value={v.id}>{v.label}</option>)}
          </select>
          <button className="primary" onClick={()=>send('voice.preview',{text:prefs[key],patch:{lang}})}>Preview</button>
        </div>
      </div>
    )
  }

  const compareVoices = catalog.filter(v => v.lang === compareLang && !v.fallback)
  const action = confirm || deletion

  return <>
    {problem && <p role="alert" className="text-amber-200">{problem}</p>}
    {info.micError && <p className="text-amber-200">{info.micError}</p>}
    {prefs.mic && prefs.speaker_mode==='owner' && !spk?.enrolled && (
      <p role="alert" className="text-amber-200">Owner only is on. Register five voice samples under Speaker recognition to start voice commands.</p>
    )}
    {info.verified ? <>
      <div className="setting">Owner controls<button className="primary" onClick={()=>send('lock')}>Lock</button></div>

      <h3>Voice settings</h3>
      {selectDevice('output')}
      {voiceSelect('en', 'English voice')}
      {voiceSelect('mr', 'Marathi voice')}
      {voiceSelect('hi', 'Hindi voice')}

      <div className="my-2">
        <div className="setting">
          <span>Compare voices</span>
          <select value={compareLang} onChange={e=>setCompareLang(e.target.value as 'en'|'mr'|'hi')}>
            <option value="en">English</option>
            <option value="mr">Marathi</option>
            <option value="hi">Hindi</option>
          </select>
        </div>
        <div className="flex flex-wrap gap-2 mt-1">
          {compareVoices.map(v => (
            <button key={v.id} className="primary" onClick={()=>send('voice.compare',{text:v.id,patch:{lang:compareLang}})}>
              {v.label.split(' · ')[0]}{v.online ? ' (online)' : ''}
            </button>
          ))}
        </div>
        <p className="hint mt-1">Online neural voices send only the spoken reply text; raw microphone audio never leaves this device.</p>
      </div>

      <div className="flex flex-wrap gap-2 my-2">
        {([['Relaxed','relaxed'],['Normal','normal'],['Fast','fast'],['Very Fast','very_fast']] as const).map(([label,key])=>(
          <button key={key} className="primary" onClick={()=>{
            const base = presets[key] ?? 1.15
            configure({
              speed: base,
              speed_en: base,
              speed_hi: Math.max(0.8, Number((base - 0.05).toFixed(2))),
              speed_mr: Math.max(0.8, Number((base - 0.05).toFixed(2))),
            })
          }}>{label}</button>
        ))}
      </div>
      {range('speed_en','English speed',0.8,1.6,0.05)}
      {range('speed_hi','Hindi speed',0.8,1.6,0.05)}
      {range('speed_mr','Marathi speed',0.8,1.6,0.05)}
      {range('volume','Speaker volume',0,1,0.01)}
      <label className="setting">Preferred language<select value={prefs.language} onChange={e=>configure({language:e.target.value})}>
        {Object.entries(info.languages).map(([key,title])=><option value={key} key={key}>{title}</option>)}
      </select></label>
      {toggle('detect','Automatic language detection')}
      {toggle('greeting','Startup greeting')}

      <h3>Microphone settings</h3>
      {toggle('mic','Hands-free microphone',true)}
      {selectDevice('input')}
      {range('sensitivity','Mic sensitivity',0.25,3,0.05)}
      {toggle('noise_suppression','Background noise suppression')}
      {toggle('echo_cancellation','Echo cancellation')}
      <div className="setting">
        <span>Ambient noise floor</span>
        <button className="primary" onClick={()=>send('mic.calibrate')}>Calibrate (3s)</button>
      </div>

      <h3>Speaker recognition</h3>
      <label className="setting">Listening mode
        <select value={prefs.speaker_mode} onChange={e=>configure({speaker_mode:e.target.value as SpeakerMode})}>
          <option value="off">Everyone (no filtering)</option>
          <option value="owner">Owner only (Aryan)</option>
          <option value="active">Active speaker tracking</option>
        </select>
      </label>
      {range('speaker_threshold','Speaker match threshold',0.3,0.9,0.02)}
      <p className="hint">
        {spk?.available
          ? spk.enrolled
            ? `Owner profile ready (${spk.meta?.samples ?? 0} samples). Local embeddings only; raw recordings are never stored.`
            : 'No owner voice profile yet. Speak 5 short samples (English, Hindi & Marathi) to register.'
          : 'Speaker verification model unavailable locally.'}
        {spk?.capturing ? ' Recording sample (3s)…' : ''}
        {spk?.samplesCollected && !spk.completed ? ` Progress: ${spk.samplesCollected}/${spk.target ?? 5}.` : ''}
        {spk?.testStatus ? ` Last test: ${spk.testStatus} (${(spk.testScore ?? 0).toFixed(2)}).` : ''}
      </p>
      <div className="flex flex-wrap gap-2 my-2">
        <button className="primary" disabled={!spk?.available || spk.capturing || !info.micLive} onClick={()=>send('speaker.enroll')}>
          {spk?.enrolled ? 'Re-register sample' : 'Register my voice'}
        </button>
        <button className="primary" disabled={!spk?.enrolled || spk.capturing || !info.micLive} onClick={()=>send('speaker.test')}>Verify my voice</button>
        {spk?.enrolled && <button className="primary" onClick={()=>send('speaker.delete',{confirm:true})}>Delete profile</button>}
      </div>
      <p className="hint">Note: speaker recognition reduces background interruptions and is not cryptographic authentication.</p>

      <h3>Conversation settings</h3>
      {range('wake','Wake confidence',0.25,0.95,0.05)}
      {range('interrupt_sensitivity','Interruption sensitivity',0.5,0.95,0.05)}
      {range('timeout','Conversation timeout (s)',10,300,5)}
      {toggle('allow_natural_interrupt','Allow natural interruption (otherwise require stop command)')}
      {toggle('diagnostics','Developer audio diagnostics (press D)')}

      <h3>Code updates</h3>
      <p className="hint">
        Try saying “Change your particle sphere colour to blue.” For other proposals,
        selected source snippets go to your configured AI provider. Review each change before applying it.
        Applying restarts UniVerse and locks owner controls.
      </p>
      {agentStatus?.message && <p role="status" className="my-2">{agentStatus.message}</p>}
      {agentStatus && !agentStatus.supervised && <p className="hint">Start with npm run dev:all to enable supervised updates.</p>}
      <div className="flex flex-wrap gap-2 my-2">
        <button className="primary" disabled={agentStatus?.running} onClick={()=>send('agent.inspect')}>Inspect repository</button>
        <label className="flex items-center gap-1 text-xs">
          <input type="checkbox" checked={agentMigration} onChange={e=>setAgentMigration(e.target.checked)}/>
          Evaluate language migration
        </label>
      </div>
      {agentRepo && (
        <p className="hint">
          {agentRepo.backendModules.length} backend · {agentRepo.frontendModules.length} frontend · {agentRepo.tests.length} tests ·{' '}
          {agentRepo.totalSourceLines} lines · {agentRepo.isolationMode} · {agentRepo.backupsCount} backups
        </p>
      )}
      <form className="setting" onSubmit={e=>{
        e.preventDefault()
        if (!agentGoal.trim()) return
        send('agent.propose',{text:agentGoal.trim(),patch:{migration:agentMigration}})
        setAgentGoal('')
      }}>
        <input value={agentGoal} maxLength={400} placeholder="Improvement goal (e.g. optimize voice queue)"
          onChange={e=>setAgentGoal(e.target.value)}/>
        <button className="primary" disabled={agentStatus?.running}>Propose</button>
      </form>
      {[...(agentStatus?.proposals || [])].sort((a,b)=>Number(b.id===agentStatus?.review)-Number(a.id===agentStatus?.review)).map(p => (
        <div key={p.id} className="my-2 p-2 rounded border border-white/15 text-xs space-y-1">
          <div className="flex justify-between gap-2">
            <strong>{p.summary}</strong>
            <span className="opacity-75">{p.status}{p.coreRuntime ? ' · CORE' : ''}</span>
          </div>
          {p.rationale && <p className="hint">{p.rationale}</p>}
          {p.migrationNote && <p className="hint">Migration: {p.migrationNote}</p>}
          {p.securityViolations.length > 0 && <p className="text-amber-200">{p.securityViolations.join('; ')}</p>}
          {p.files.length > 0 && <p className="hint">Files: {p.files.join(', ')}</p>}
          {p.verification && (
            <p className="hint">
              Sandbox ({p.verification.mode}, {p.verification.durationMs} ms):{' '}
              {p.verification.checks.map(c => `${c.name}=${c.passed ? 'PASS' : 'FAIL'}`).join(' · ')}
            </p>
          )}
          {p.verification?.checks.filter(c=>!c.passed).map(c=>(
            <pre key={c.name} className="max-h-32 overflow-auto whitespace-pre-wrap">{c.detail}</pre>
          ))}
          {p.diffs.map(d => (
            <pre key={d.file} className="max-h-32 overflow-auto bg-black/40 p-1 rounded text-[10px] whitespace-pre-wrap">{d.diff}</pre>
          ))}
          <fieldset disabled={agentStatus?.running} className="flex flex-wrap gap-2">
            {p.status === 'pending_approval' && agentStatus?.supervised && (
              <button className="primary" onClick={()=>{
                if (window.confirm(`Apply verified proposal "${p.summary}"? An automatic backup will be created.`)) {
                  send('agent.apply',{text:p.id,confirm:true})
                }
              }}>Approve & Apply</button>
            )}
            {['draft','failed_checks','pending_approval'].includes(p.status) && (
              <button className="primary" onClick={()=>send('agent.verify',{text:p.id})}>Verify in sandbox</button>
            )}
            {p.status === 'applied' && agentStatus?.supervised && (
              <button className="primary" onClick={()=>{
                if (window.confirm(`Rollback "${p.summary}" to pre-change backup?`)) {
                  send('agent.rollback',{text:p.id,confirm:true})
                }
              }}>Rollback</button>
            )}
            {['draft','pending_approval','failed_checks','advisory'].includes(p.status) && (
              <button className="primary" onClick={()=>send('agent.reject',{text:p.id})}>Reject</button>
            )}
          </fieldset>
        </div>
      ))}

      <h3>Privacy and tools</h3>
      {toggle('research','Web research',true)}
      {toggle('camera','Camera access',true)}
      {toggle('memory','Personal memory',true)}
      <label className="setting">Weather city
        <input value={city??prefs.city} placeholder="City" maxLength={80}
          onChange={e=>setCity(e.target.value)} onBlur={()=>{if(city!=null)configure({city})}}/>
      </label>
      {action ? <div className="my-3"><p>Delete {action==='all'?'all local records and preferences':action} permanently?</p>
        <div className="flex gap-2 mt-2">{['Cancel','Delete'].map(label=>
          <button key={label} className="primary" onClick={()=>{
            if(label==='Delete') send('delete',{text:action,confirm:true})
            setConfirm('')
            useSession.setState({deletion:''})
          }}>{label}</button>)}</div>
      </div> : <div className="flex flex-wrap gap-2">
        {['history','memories','all'].map(k=><button className="primary" key={k} onClick={()=>setConfirm(k)}>Delete {k}</button>)}
      </div>}
    </> : <>
      {prefs.mic && <button className="primary" onClick={()=>configure({mic:false})}>Disable microphone</button>}
      <p className="hint my-2">Unlock with the eight-digit code in backend/data/owner-code.txt to manage voice and privacy settings.</p>
      <form className="setting" onSubmit={e=>{e.preventDefault();send('unlock',{text:code});setCode('')}}>
        <input aria-label="Owner code" required autoComplete="off" type="password" inputMode="numeric" pattern="[0-9]{8}" maxLength={8}
          placeholder="Owner code" value={code} onChange={e=>setCode(e.target.value)}/>
        <button className="primary">Unlock</button>
      </form>
    </>}
    <h3>Device · UniVerse {info.version}</h3>
    <div className="hint space-y-1">
      {Object.entries(info.providers).map(([name,status])=><p key={name} className="capitalize">{name} · {status}</p>)}
      <p>Profile: {info.deviceProfile ?? 'macos'} · STT: {info.sttModel ?? 'local'}</p>
      <p>{hw.system} · CPU {hw.cpu??'–'}% · RAM {hw.ram??'–'}% </p>
      <p>{hw.devices.map(d=>d.name).join(' · ') || 'No audio devices detected'}</p>
      <p>{hw.serial.join(' · ')}</p>
      <p>{Object.keys(hw.sensors).join(' · ') || 'No external sensor readings'}</p>
      {hw.simulation && <p>Simulation available in standalone preview.</p>}
      {info.firstMs!=null && <p>First token {info.firstMs} ms · TTS {info.ttsMs??'–'} ms · First audio {info.speechMs??'–'} ms · STT {info.sttMs??'–'} ms</p>}
    </div>
  </>
}

export function SettingsScreen({close}:{close:()=>void}) {
  const {hardware,tuning,tune}=useDeviceStore()
  return <Sheet title="Settings" close={close}>
    <label className="setting">Graphics quality
      <select value={tuning.quality} onChange={e=>tune({quality:e.target.value as Quality})}>
        <option value="adaptive">Adaptive</option><option value="high">High</option><option value="low">Low</option>
      </select>
    </label>
    {standalone ? <>
      <label className="setting">Mic sensitivity<input type="range" min="0.25" max="3" step="0.05"
        value={tuning.sensitivity} onChange={e=>tune({sensitivity:Number(e.target.value)})}/></label>
      {hardware && <p>Simulated hardware · {hardware.temperatureC}°C · {hardware.humidity}% humidity · GPS {hardware.gps?'available':'offline'}</p>}
    </> : <Controls/>}
  </Sheet>
}
