import { useEffect, useState } from 'react'
import { Clock3, CircleStop, ChevronRight, Bell } from 'lucide-react'
import { Sheet } from '../common/Sheet'
import { send, useSession } from '../../services/connection'
import { useDeviceStore } from '../../store/useDeviceStore'

function Countdown({ due }: {due:number}) {
  const [now,setNow] = useState(()=>Date.now())
  useEffect(()=>{
    const id=setInterval(()=>setNow(Date.now()),500)
    return ()=>clearInterval(id)
  },[])
  const n=Math.max(0,Math.ceil((due-now)/1000))
  return <span className="countdown"><Clock3 size={17}/>{Math.floor(n/60)}:{String(n%60).padStart(2,'0')}</span>
}

function Answer({text}:{text:string}) {
  const lines=text.split('\n')
  const cells=(line:string)=>line.replace(/^\||\|$/g,'').split('|').map(c=>c.trim())
  const start=lines.findIndex((line,i)=>line.includes('|') && /^\s*\|?\s*:?-+/.test(lines[i+1]||''))
  if (start<0) return <p className="whitespace-pre-wrap">{text}</p>
  let end=start+2
  while (lines[end]?.includes('|')) end++
  return <>
    <p>{lines.slice(0,start).join(' ')}</p>
    <div className="overflow-x-auto my-4"><table>
      <thead><tr>{cells(lines[start]).map((s,i)=><th key={i}>{s}</th>)}</tr></thead>
      <tbody>{lines.slice(start+2,end).map((line,i)=><tr key={i}>{cells(line).map((s,j)=><td key={j}>{s}</td>)}</tr>)}</tbody>
    </table></div>
    <p>{lines.slice(end).join(' ')}</p>
  </>
}

export function SessionResult() {
  const {transcript,response,progress,sources,notice,timer,problem} = useSession()
  const [open,setOpen] = useState(false)
  const mode = useDeviceStore(s=>s.mode)
  const busy = ['speaking','thinking','researching','transcribing'].includes(mode)
  const label = notice || problem || progress || response || transcript
  return <>
    {timer>0 && <Countdown due={timer}/>}
    {label && <div className="response-strip">
      <button onClick={()=>setOpen(true)} aria-label="View answer">
        {notice && <Bell size={18}/>}<span className="truncate">{label}</span><ChevronRight size={18}/>
      </button>
      {busy && <button aria-label="Interrupt" onClick={()=>send('cancel')}><CircleStop/></button>}
    </div>}
    {open && <Sheet title={notice?'Notification':'UniVerse'} close={()=>{
      if (notice) send('dismiss')
      useSession.setState({problem:''})
      setOpen(false)
    }}>
      <div className="answer">
        {notice && <p>{notice}</p>}
        <p className="text-zinc-400 mb-3">{transcript}</p>
        <Answer text={response || progress}/>
        {sources.map((s,i)=>/^https?:\/\//.test(s.url) &&
          <a className="block py-3 text-cyan-200" key={s.url} href={s.url} target="_blank" rel="noopener noreferrer">[{i+1}] {s.title} {s.date}</a>)}
        {problem && <p className="text-amber-300">{problem}</p>}
      </div>
    </Sheet>}
  </>
}
