import { chromium } from 'playwright-core'
import assert from 'node:assert/strict'

const app='http://127.0.0.1:5173'
const url='http://127.0.0.1:8000/health'
const health=await (await fetch(url)).json()
assert.equal(health.service,'UniVerse')
assert.equal(health.ready,true)
for(const path of ['/backend/.env','/backend/data/owner-code.txt','/backend/.env?raw','/backend/data/universe.sqlite']){
  const res=await fetch(app+path)
  assert.ok([403,404].includes(res.status),path+' '+res.status)
}
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try {
  const page=await browser.newPage({viewport:{width:1024,height:600}})
  const errors=[]
  page.on('pageerror', e=>errors.push(e.message))
  page.on('console',msg=>{if(msg.type()==='error') errors.push(msg.text())})
  await page.goto(app)
  const live=()=>page.locator('.device-state').filter({hasText:/Mic off|Mic on|Starting mic/}).waitFor({timeout:8000})
  await live()
  await page.waitForTimeout(1250)
  await page.screenshot({path:'test-results/universe.png'})
  assert.equal(await page.locator('.microphone').count(),0)
  await page.getByRole('button',{name:'Settings'}).click()
  await page.getByLabel('Owner code').waitFor()
  await page.screenshot({path:'test-results/settings.png'})
  await page.getByRole('button',{name:'Close'}).click()
  await page.reload()
  await live()
  assert.deepEqual(errors,[])
  console.log('Health, file privacy, backend connection, settings and reload passed')
} finally { await browser.close() }
