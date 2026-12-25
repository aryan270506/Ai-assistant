import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'

if (!existsSync('backend/.venv/bin/python')) {
  console.error('Run bash backend/scripts/install.sh first.')
  process.exit(1)
}
const api = spawn('./.venv/bin/python', ['-m','scripts.supervise'], { cwd:'backend', stdio:'inherit' })
const web = spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--strictPort'],{stdio:'inherit'})
let stopping = false
function stop(code) {
  if (stopping) return
  stopping = true
  process.exitCode = code
  for (const child of [web,api]) if (child.exitCode === null) child.kill('SIGTERM')
}
for (const child of [api,web]) {
  child.on('exit',code => stop(code ?? 1))
  child.on('error',() => stop(1))
}
for (const signal of ['SIGINT','SIGTERM']) process.on(signal,()=>stop(0))
