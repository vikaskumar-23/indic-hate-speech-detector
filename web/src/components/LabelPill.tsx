import type { Label } from '../api/types'

const STYLES: Record<Label, { text: string; className: string }> = {
  // The model was trained on "hateful or offensive", so the label says both.
  hate: { text: 'Hateful or offensive', className: 'bg-hate-wash text-hate ring-hate/30' },
  not_hate: { text: 'Not flagged', className: 'bg-clean-wash text-clean ring-clean/30' },
  no_text: { text: 'Nothing to check', className: 'bg-wash text-muted ring-rule' },
}

export function LabelPill({ label, size = 'md' }: { label: Label; size?: 'md' | 'lg' }) {
  const style = STYLES[label]
  const sizing = size === 'lg' ? 'px-4 py-1 text-lg' : 'px-2 py-0.5 text-sm'
  return (
    <span
      className={`inline-flex items-center rounded-full font-semibold ring-1 ring-inset ${sizing} ${style.className}`}
    >
      {style.text}
    </span>
  )
}
