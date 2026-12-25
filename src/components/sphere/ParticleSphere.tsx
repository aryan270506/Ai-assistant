import { Component, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { AdditiveBlending, BufferGeometry, ShaderMaterial, Vector3 } from 'three'
import { useDeviceStore } from '../../store/useDeviceStore'
import { useAudioAnalyzer } from '../../hooks/useAudioAnalyzer'
import { makeCloud } from '../../utils/particles'
import { advance, canvasRatio, createDynamics, metrics, touch } from './dynamics'
import vertexShader from '../../shaders/cloud.vert.glsl?raw'
import fragmentShader from '../../shaders/cloud.frag.glsl?raw'
import { CanvasFallback } from './CanvasFallback'

function Cloud() {
  const count = useDeviceStore(s => s.tuning.count)
  const sleeping = useDeviceStore(s => s.mode === 'sleeping')
  const data = useMemo(() => makeCloud(count), [count])
  const dynamics = useRef(createDynamics())
  const material = useRef<ShaderMaterial>(null)
  const geo = useRef<BufferGeometry>(null)
  const audio = useAudioAnalyzer()
  const invalidate = useThree(state => state.invalidate)
  const uniforms = useMemo(() => ({
    success:{value:0}, offline:{value:0}, research:{value:0}, scan:{value:0},
    clockTime: { value: 0 }, spin: { value: 0 }, energy: { value: 0 },
    listening: { value: 0 }, thinking: { value: 0 }, speaking: { value: 0 },
    sleeping: { value: 0 }, fault: { value: 0 }, ripple: { value: 0 },
    motion: { value: 1 }, dotScale: { value: 1 }, sphereScale: { value: 1 },
    tint: { value: new Vector3() }, levels: { value: audio.levels },
  }), [audio])

  useEffect(() => {
    if (!sleeping) return
    const timer = window.setInterval(() => invalidate(), 100)
    return () => window.clearInterval(timer)
  }, [sleeping, invalidate])

  useFrame(({ gl }, delta) => {
    const d = dynamics.current
    const tuning = advance(d, audio, delta)
    metrics.renderer = 'WebGL'
    geo.current?.setDrawRange(0, Math.min(count, metrics.count))
    const u = material.current!.uniforms
    u.levels.value = audio.levels
    u.clockTime.value = d.time
    u.spin.value = d.spin
    u.listening.value = d.listening
    u.thinking.value = d.thinking
    u.speaking.value = d.speaking
    u.sleeping.value = d.sleeping
    u.research.value = d.research
    u.scan.value = d.scan
    u.offline.value = d.offline
    u.success.value = d.success
    u.fault.value = d.error
    u.ripple.value = touch.pulse
    u.motion.value = d.motion
    u.energy.value = d.energy
    u.sphereScale.value = tuning.scale / canvasRatio
    const diameter = gl.domElement.width / canvasRatio
    u.dotScale.value = Math.max(4.6, diameter * 0.0155) * tuning.size
    const color = parseInt(tuning.color.slice(1), 16)
    u.tint.value.set(color >> 16, (color >> 8) & 255, color & 255).divideScalar(255)
  })

  return (
    <points frustumCulled={false}>
      <bufferGeometry ref={geo} key={count}>
        <bufferAttribute attach="attributes-position" args={[data.position, 3]} />
        <bufferAttribute attach="attributes-seeds" args={[data.seeds, 4]} />
      </bufferGeometry>
      <shaderMaterial ref={material}
        uniforms={uniforms} vertexShader={vertexShader} fragmentShader={fragmentShader}
        blending={AdditiveBlending} premultipliedAlpha transparent depthTest={false} depthWrite={false}
        toneMapped={false}
      />
    </points>
  )
}

class RendererBoundary extends Component<{children: ReactNode}> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? <CanvasFallback /> : this.props.children }
}

function canRender() {
  try {
    const context = document.createElement('canvas').getContext('webgl2')
    context?.getExtension('WEBGL_lose_context')?.loseContext()
    return !!context
  } catch { return false }
}

export function ParticleSphere() {
  const [webgl] = useState(canRender)
  const quality = useDeviceStore(s => s.tuning.quality)
  const sleeping = useDeviceStore(s => s.mode === 'sleeping')
  return (
    <div className="orb" aria-hidden="true" onPointerDown={() => { touch.pulse = 1 }}>
      <div className="orb-canvas" style={{ width: canvasRatio * 100 + '%' }}>
        <RendererBoundary>
          {webgl ? (
            <Canvas
              gl={{ antialias: false, alpha: true, powerPreference: 'low-power' }}
              dpr={[1, quality === 'low' ? 1 : quality === 'high' ? 2 : 1.75]}
              frameloop={sleeping ? 'demand' : 'always'}
              fallback={<CanvasFallback />}
            >
              <Cloud />
            </Canvas>
          ) : <CanvasFallback />}
        </RendererBoundary>
      </div>
    </div>
  )
}
