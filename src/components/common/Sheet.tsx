import { useEffect, useRef, type ReactNode } from 'react'
import { X } from 'lucide-react'

export function Sheet({ title, close, children }: { title: string, close: () => void, children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return (
    <dialog className="sheet" ref={ref} aria-label={title} onCancel={close}
      onClick={e => { if (e.target === ref.current) close() }}>
      <div className="p-5">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xl font-medium">{title}</h2>
          <button className="close flex items-center justify-center" aria-label="Close" onClick={close}><X /></button>
        </div>
        {children}
      </div>
    </dialog>
  )
}
