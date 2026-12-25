import { useEffect, useRef } from 'react'
import { useAudioAnalyzer } from '../../hooks/useAudioAnalyzer'
import { useDeviceStore } from '../../store/useDeviceStore'
import { makeCloud } from '../../utils/particles'
import { advance, canvasRatio, createDynamics, metrics, touch } from './dynamics'

// Lower-cost projected particles for devices without WebGL 2.
export function CanvasFallback() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const count = useDeviceStore(s => s.tuning.count)
  const audio = useAudioAnalyzer()
  useEffect(() => {
    const el = canvas.current!
    const ctx = el.getContext('2d')!
    const d = createDynamics()
    const { position, seeds } = makeCloud(count)
    const resize = new ResizeObserver(() => {
      el.width = el.height = Math.round(el.clientWidth * Math.min(devicePixelRatio, 1.5))
    })
    resize.observe(el)
    let last = performance.now()
    let frame = 0
    function draw(now: number) {
      frame = requestAnimationFrame(draw)
      const dt = (now - last) / 1000
      if (dt < (useDeviceStore.getState().mode === 'sleeping' ? 0.1 : 0.031)) return
      last = now
      const tuning = advance(d, audio, dt)
      metrics.renderer = 'Canvas 2D'
      const center = el.width / 2
      const r = center * tuning.scale / canvasRatio
      const c = Math.cos(d.spin), s = Math.sin(d.spin)
      ctx.clearRect(0, 0, el.width, el.height)
      const tint = parseInt(tuning.color.slice(1), 16)
      const voice = d.speaking + d.listening + d.research
      ctx.fillStyle = 'rgb(' + [(tint >> 16) - 117 * voice - 100 * d.thinking - 164 * d.success,
        ((tint >> 8) & 255) - 90 * d.thinking - 158 * d.error - 100 * d.offline, (tint & 255) - 158 * d.error - 212 * d.offline - 127 * d.success].join(',') + ')'
      for (let i = 0; i < metrics.count; i++) {
        const j = i * 3
        const phase = seeds[i * 4]
        const y = position[j + 1]
        const z = position[j + 2] * c + position[j] * s
        const x = position[j] * c - position[j + 2] * s
        const drift = Math.sin(phase + d.time * (0.5 + seeds[4 * i + 1]))
        const beat = audio.levels[seeds[i * 4 + 3]]
        const wave = Math.sin(6 * y - 2.5 * d.time)
        const radius = r * (1 + (0.03 * drift + 0.02 * Math.sin(d.time) +
          (0.024 + 0.09 * (d.thinking + d.research) + 0.07 * touch.pulse) * wave) * d.motion)
        const response = 0.45 + 1.45 * seeds[i * 4 + 2] ** 2
        const lift = r * d.motion * response * ((0.55 * d.energy + 0.9 * beat) *
          (0.13 + 0.10 * Math.sin(10 * y + 3 * x - 6 * d.time + phase * 0.32)) + 0.10 * touch.pulse)
        const depth = Math.min(1, Math.max(0.02, (z - 0.09) * 5.5))
        const shade = Math.max(0.25, Math.min(1, 1.25 + y))
        ctx.globalAlpha = Math.min(1, depth * shade * (0.52 + seeds[4 * i + 2] * 0.49) *
          (1 - 0.8 * d.sleeping) * (1 + d.energy))
        ctx.beginPath()
        const px = (x + d.thinking * wave * 0.09) * radius + lift * (1.28 * x + 0.36 * drift)
        const py = y * radius + lift * (0.85 * y + 0.36 * Math.cos(phase + d.time))
        ctx.arc(center + px, center + py,
          Math.max(1, r * 0.007) * tuning.size * (1 + 0.2 * drift), 0, Math.PI * 2)
        ctx.fill()
      }
    }
    frame = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(frame); resize.disconnect() }
  }, [audio, count])
  return <canvas className="size-full" ref={canvas} />
}
