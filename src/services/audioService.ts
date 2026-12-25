import { bands, readBands, voiceLevel } from '../utils/signal'

// Only one input or playback graph can own the analyser. Requests can be
// cancelled even while the OS permission dialog is still open.
class LocalAudio {
  private context?: AudioContext
  private analyser?: AnalyserNode
  private stream?: MediaStream
  private source?: AudioBufferSourceNode | MediaStreamAudioSourceNode
  private samples = new Float32Array(2048)
  private spectrum = new Uint8Array(1024)

  private open() {
    this.stop()
    const context = new AudioContext()
    this.context = context
    const analyser = context.createAnalyser()
    analyser.fftSize = this.samples.length
    analyser.smoothingTimeConstant = 0.68
    this.analyser = analyser
    return { context, analyser }
  }

  async listen(onDisconnect: () => void) {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Microphone unavailable')
    const { context, analyser } = this.open()
    await context.resume()
    if (this.context !== context) return
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
    if (this.context !== context) {
      stream.getTracks().forEach(track => track.stop())
      return
    }
    this.stream = stream
    stream.getAudioTracks()[0].onended = onDisconnect
    this.source = context.createMediaStreamSource(stream)
    this.source.connect(analyser) // No connection to the speakers for microphone input.
  }

  async play(data: ArrayBuffer, onEnd: () => void) {
    const { context, analyser } = this.open()
    await context.resume()
    const buffer = await context.decodeAudioData(data)
    if (this.context !== context) return
    const source = context.createBufferSource()
    this.source = source
    source.buffer = buffer
    source.connect(analyser).connect(context.destination)
    source.onended = onEnd
    source.start()
  }

  read(sensitivity: number, levels: Float32Array) {
    const analyser = this.analyser
    if (!analyser) {
      levels.fill(0, 0, bands)
      return 0
    }
    analyser.getFloatTimeDomainData(this.samples)
    analyser.getByteFrequencyData(this.spectrum)
    readBands(this.spectrum, analyser.context.sampleRate / analyser.fftSize, levels)
    return voiceLevel(this.samples, sensitivity)
  }

  stop() {
    this.stream?.getTracks().forEach(track => {
      track.onended = null
      track.stop()
    })
    if (this.source && 'onended' in this.source) {
      this.source.onended = null
      this.source.stop()
    }
    this.source?.disconnect()
    this.analyser?.disconnect()
    void this.context?.close()
    this.context = this.analyser = this.stream = this.source = undefined
  }
}

export const audioService = new LocalAudio()
