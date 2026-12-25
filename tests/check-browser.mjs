import { chromium } from 'playwright-core'
import assert from 'node:assert/strict'

const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--enable-unsafe-swiftshader'],
})
const url = 'http://127.0.0.1:5173/?standalone=1'
const errors = []
async function openPage(fallback = false, dpr = 1) {
  const page = await browser.newPage({viewport: {width: 1024, height: 600}, deviceScaleFactor: dpr})
  page.on('pageerror', e => errors.push(e.message))
  page.on('console', msg => {
    if (msg.type() === 'error') errors.push(msg.text())
    if (msg.type() === 'warning') console.log('Warning', msg.text())
  })
  if (fallback) await page.addInitScript(() => {
    const getContext = HTMLCanvasElement.prototype.getContext
    HTMLCanvasElement.prototype.getContext = function (type, ...args) {
      return type === 'webgl2' ? null : getContext.call(this, type, ...args)
    }
  })
  await page.goto(url)
  await page.waitForSelector('canvas')
  await page.waitForTimeout(1400)
  return page
}
try {
  const page = await openPage()
  page.setDefaultTimeout(7000)
  const shot = name => page.screenshot({ path: 'test-results/' + name + '.png' })
  const button = name => page.getByRole('button', { name, exact: true })
  const state = mode => page.waitForSelector('[data-mode="' + mode + '"]')
  const toggle = () => page.keyboard.press('d')
  await shot('idle')
  await toggle()
  await page.waitForSelector('aside')
  const performanceLabel = await page.locator('aside strong').innerText()
  console.log(performanceLabel)
  assert.match(performanceLabel, /WebGL/)
  // Freeze rotation, then compare captures entirely inside the sphere.
  const rotation = page.getByLabel('Rotation')
  await rotation.press('Home')
  assert.equal(await rotation.inputValue(), '0')
  await toggle()
  await page.waitForTimeout(1650)
  const center = { clip: { x: 390, y: 106, width: 244, height: 244 } }
  const before = await page.screenshot(center)
  await page.waitForTimeout(480)
  assert.notDeepEqual(await page.screenshot(center), before)
  console.log('Particle motion with rotation disabled passed')
  await toggle()
  await button('Reset particles').click()
  await toggle()
  for (const mode of ['listening','thinking','speaking','sleeping','error']) {
    await toggle()
    await page.locator('aside button').filter({hasText:new RegExp('^' + mode + '$','i')}).click()
    await toggle()
    await state(mode)
    await page.waitForTimeout(1080)
    const bars = page.locator('.voice-wave i')
    const hasVoiceMeter = mode === 'listening' || mode === 'speaking'
    assert.equal(await bars.count(), hasVoiceMeter ? 9 : 0)
    if (hasVoiceMeter) {
      const height = (await bars.nth(4).boundingBox()).height
      await page.waitForTimeout(220)
      assert.notEqual((await bars.nth(4).boundingBox()).height, height)
    }
    await shot(mode)
    console.log('Rendered', mode)
  }
  await state('idle')
  for (const resolution of ['800x480','1280x720','1024x600']) {
    const [width,height] = resolution.split('x').map(Number)
    await page.setViewportSize({width,height})
    await toggle()
    await page.locator('aside select').selectOption(resolution)
    await toggle()
    await page.waitForTimeout(400)
    const display = await page.locator('.device').boundingBox()
    assert.equal(display.width, width)
    assert.equal(display.height, height)
    const orb = await page.locator('.orb').boundingBox()
    const prompt = await page.locator('.prompt').boundingBox()
    const dock = await page.locator('.dock').boundingBox()
    assert.ok(orb.y > 0 && orb.y + orb.height < prompt.y)
    assert.ok(prompt.y + prompt.height < dock.y && dock.y + dock.height < height)
    for (const control of await page.locator('.dock button').all()) {
      const {width:w, height:h} = await control.boundingBox()
      assert.ok(w >= 48 && h >= 48)
    }
    await shot(resolution)
  }
  console.log('All three display sizes passed')
  // Inject local MediaStreams at the capture boundary. No OS devices or permissions.
  await page.evaluate(() => {
    window.tracks = []
    navigator.mediaDevices.getUserMedia = async ({audio, video}) => {
      let stream
      if (audio && !video) {
        const context = new AudioContext()
        const input = context.createMediaStreamDestination()
        const testTone = context.createOscillator()
        testTone.connect(input)
        window.testTone = testTone
        await context.resume()
        window.testContext = context
        stream = input.stream
      } else if (video && !audio) {
        const canvas = document.createElement('canvas')
        stream = canvas.captureStream(10)
        canvas.getContext('2d').fillRect(0, 0, 200, 200)
      } else throw new Error('Unexpected capture request')
      window.tracks.push(...stream.getTracks())
      return stream
    }
  })
  await button('Start listening').click()
  await state('listening')
  const dotsAreRound = () => {
    const dots = document.querySelectorAll('.voice-wave i')
    return dots.length === 9 && [...dots].every(dot => dot.offsetWidth === dot.offsetHeight)
  }
  await page.waitForTimeout(550)
  assert.ok(await page.evaluate(dotsAreRound))
  await shot('listening-quiet')
  await page.evaluate(() => window.testTone.start())
  await page.waitForFunction(async () => {
    const { audioService } = await import('/src/services/audioService.ts')
    return audioService.read(1, new Float32Array(8)) > 0.02
  })
  await page.waitForTimeout(720)
  assert.ok((await page.locator('.voice-wave i').nth(4).boundingBox()).height > 41)
  await shot('loud-input')
  await page.evaluate(() => window.testTone.stop())
  await page.waitForFunction(dotsAreRound)
  console.log('Quiet dots, active waveform and return to dots passed')
  await button('Stop listening').click()
  await state('idle')
  assert.equal(await page.evaluate(() => window.tracks[0].readyState), 'ended')
  await page.evaluate(() => window.testContext.close())
  await button('Camera').click()
  await button('Start preview').click()
  await page.waitForFunction(() => document.querySelector('video')?.videoWidth > 0)
  await button('Close').click()
  assert.equal(await page.evaluate(() => window.tracks[1].readyState), 'ended')
  await button('Settings').click()
  await page.locator('dialog select').selectOption('low')
  await button('Close').click()
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException('Denied','NotAllowedError'))
  })
  await button('Start listening').click()
  await page.getByText('Microphone access denied').waitFor()
  await state('idle')
  console.log('Media, controls and error recovery passed')
  await page.close()
  const retina = await openPage(false, 2)
  await retina.screenshot({path:'test-results/retina.png'})
  await retina.close()
  const fallback = await openPage(true)
  await fallback.keyboard.press('d')
  assert.match(await fallback.locator('aside strong').innerText(), /Canvas 2D/)
  await fallback.keyboard.press('d')
  await fallback.screenshot({path:'test-results/fallback.png'})
  console.log('Retina and fallback rendered')
  assert.deepEqual(errors, [])
} finally {
  console.log('Browser errors', errors)
  await browser.close()
}
