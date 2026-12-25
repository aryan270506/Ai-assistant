import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    fs: { allow: ['.'], deny: ['.env', '.env.*', '**/.git/**', '**/*.{crt,pem}', '**/backend/**'] },
    watch: { ignored: ['**/backend/**'] },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/three/build/three.core')) return 'three-core'
          if (id.includes('/three/build/')) return 'three-renderer'
          if (id.includes('/@react-three/fiber/')) return 'fiber'
        },
      },
    },
  },
})
