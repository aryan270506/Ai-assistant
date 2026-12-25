import { useEffect, useRef } from 'react'
import { subscribeToVoice } from '../../services/voiceMeter'

const heights = [10, 11, 13, 22, 40, 25, 16, 11, 10]
const band = [7, 5, 3, 1, 0, 2, 4, 6, 7]

export function VoiceWave() {
  const wave = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    const bars = Array.from(wave.current!.children) as HTMLElement[]
    const start = performance.now()
    let quiet = true
    return subscribeToVoice((energy, levels) => {
      // Show dots on entry and let the smoothed signal decay back to silence.
      const intro = Math.min(1, Math.max(0, (performance.now() - start - 180) / 160))
      const activity = Math.sqrt(Math.max(0, energy - 0.025)) * intro
      if (activity === 0 && quiet) return
      quiet = activity === 0
      for (let i = 0; i < bars.length; i++) {
        const response = i === 4 ? energy : levels[band[i]]
        const growth = (heights[i] - 4) * activity * (0.94 + 0.36 * response)
        bars[i].style.height = quiet ? '' : (4 + growth) / 26 + 'em'
      }
    })
  }, [])

  return (
    <span className="voice-wave" ref={wave} aria-hidden="true">
      {heights.map((_, i) => <i key={i} />)}
    </span>
  )
}
