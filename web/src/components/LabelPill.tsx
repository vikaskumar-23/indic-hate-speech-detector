import type { Label } from '../api/types'

const STYLES: Record<Label, { text: string; className: string }> = {
  hate: { text: 'Hate', className: 'bg-hate-wash text-hate ring-hate/30' },
  not_hate: { text: 'Not hate', className: 'bg-clean-wash text-clean ring-clean/30' },
}

export function LabelPill({ label, size = 'md' }: { label: Label; size?: 'md' | 'lg' }) {
  const style = STYLES[label]
  const sizing = size === 'lg' ? 'px-3.5 py-1 text-lg' : 'px-2 py-0.5 text-sm'
  return (
    <span
      className={`inline-flex items-center rounded-full font-semibold ring-1 ring-inset ${sizing} ${style.className}`}
    >
      {style.text}
    </span>
  )
}
