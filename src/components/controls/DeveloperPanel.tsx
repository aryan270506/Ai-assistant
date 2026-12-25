import { useEffect, useState } from 'react'
import { modes, type Preview } from '../../types/device'
import { defaults, useDeviceStore } from '../../store/useDeviceStore'
import { simulate } from '../../services/assistantService'
import { useSession } from '../../services/connection'
import { metrics } from '../sphere/dynamics'

const sliders = [
  ['count', 'Particles', 500, 9500, 100],
  ['size', 'Dot size', 0.4, 2.4, 0.05],
  ['scale', 'Sphere size', 0.5, 1.18, 0.01],
  ['rotation', 'Rotation', 0, 4, 0.1],
  ['intensity', 'Motion', 0, 1.6, 0.05],
  ['sensitivity', 'Mic sensitivity', 0.25, 3, 0.05],
  ['amplitude', 'Simulated voice', 0, 1, 0.01],
] as const

function Controls({ close }: { close: () => void }) {
  const { tuning, mode, tune, preview } = useDeviceStore()
  const diagnostics = useSession(s => s.diagnostics)
  const [stats, setStats] = useState({ ...metrics })
  useEffect(() => {
    const timer = window.setInterval(() => setStats({ ...metrics }), 500)
    return () => window.clearInterval(timer)
  }, [])
  return (
    <aside className="developer" aria-label="Development controls">
      <div className="flex justify-between items-center">
        <strong>{stats.fps} FPS · {stats.count} pts · {stats.renderer}</strong>
        <button onClick={close}>Hide (D)</button>
      </div>
      <div className="grid grid-cols-3 gap-1 py-3">
        {modes.map(m => <button key={m} className="capitalize" aria-pressed={mode === m}
          onClick={() => simulate(m)}>{m}</button>)}
      </div>
      {sliders.map(([key, name, min, max, step]) => (
        <label className="grid grid-cols-[7rem_1fr_2.5rem] items-center" key={key}>
          {name}
          <input type="range" min={min} max={max} step={step} value={tuning[key]}
            onChange={e => tune({ [key]: Number(e.target.value) })} />
          <span className="text-right">{tuning[key]}</span>
        </label>
      ))}
      <label className="setting">Particle color
        <input type="color" value={tuning.color} onChange={e => tune({color: e.target.value})} />
      </label>
      <label className="setting">Display
        <select value={preview} onChange={e => useDeviceStore.setState({ preview: e.target.value as Preview })}>
          <option value="fullscreen">Full window</option>
          {['1024x600','800x480','1280x720'].map(v => <option key={v} value={v}>{v.replace('x',' × ')}</option>)}
        </select>
      </label>
      <button className="w-full mt-2" onClick={() => { tune(defaults); simulate('idle') }}>Reset particles</button>
      {diagnostics && (
        <div className="mt-3 pt-2 border-t border-white/15 text-[11px] leading-snug space-y-0.5 opacity-90">
          <strong>Audio diagnostics ({diagnostics.profile})</strong>
          <p>Mic raw/clean: {diagnostics.rawRms} / {diagnostics.cleanRms} · Noise {diagnostics.noiseDb} dB · SNR {diagnostics.snrDb} dB</p>
          <p>VAD: {diagnostics.vad} · Calibrated: {diagnostics.calibrated ? 'yes' : 'no'}</p>
          <p>AEC: {diagnostics.aecActive ? 'active' : 'idle'} · Double-talk: {diagnostics.doubleTalk ? 'yes' : 'no'} · Corr {diagnostics.echoCorr} · Delay {diagnostics.echoDelayMs} ms</p>
          <p>Speaker: {diagnostics.speakerStatus} ({diagnostics.speakerScore}) · Enrolled: {diagnostics.speakerEnrolled ? 'yes' : 'no'}</p>
          <p>Wake: {diagnostics.wakeScore} · Lang: {diagnostics.detectedLang} · STT: {diagnostics.sttModel} ({diagnostics.sttMs ?? '–'} ms, conf {diagnostics.sttConf})</p>
          <p>TTS: {diagnostics.ttsVoice} ({diagnostics.ttsMs ?? '–'} ms) · Q: {diagnostics.audioQueue} · Underruns: {diagnostics.underruns}</p>
          <p>Interrupt: {diagnostics.interruptDecision} ({diagnostics.interruptReason || '–'}) {diagnostics.interruptMs != null ? diagnostics.interruptMs + ' ms' : ''}</p>
          <p>Duplex: {diagnostics.turnState ?? 'idle'} · intent {diagnostics.lastIntent ?? 'none'} · paused {diagnostics.pausedPhrases ?? 0} · backch {diagnostics.backchannelsIgnored ?? 0} · echoRej {diagnostics.echoRejected ?? 0}</p>
          <p>Latency: token {diagnostics.firstTokenMs ?? '–'} ms · first audio {diagnostics.firstAudioMs ?? '–'} ms · wake {diagnostics.wakeMs ?? '–'} ms</p>
          <p>CPU {diagnostics.cpu ?? '–'}% · RAM {diagnostics.ram ?? '–'}% · SR {diagnostics.sampleRate} Hz</p>
        </div>
      )}
    </aside>
  )
}

export function DeveloperPanel() {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    function keydown(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement && e.target.type!=='range') return
      if (!e.metaKey && !e.ctrlKey && !e.altKey && !e.repeat && e.key.toLowerCase() === 'd') setOpen(v => !v)
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  }, [])
  return open ? <Controls close={() => setOpen(false)} /> : null
}
