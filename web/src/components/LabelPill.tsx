import type { Label } from '../api/types'
import { ANSWER } from '../lib/queue'

const STYLES: Record<Label, string> = {
  hate: 'bg-hate-wash text-hate ring-hate/30',
  not_hate: 'bg-clean-wash text-clean ring-clean/30',
  no_text: 'bg-wash text-muted ring-rule',
}

/** The answer in words. The word carries the meaning; colour only repeats it. */
export function LabelPill({ label, size = 'md' }: { label: Label; size?: 'md' | 'lg' }) {
  const sizing = size === 'lg' ? 'px-4 py-1 text-lg' : 'px-2.5 py-0.5 text-sm'
  return (
    <span
      className={`inline-flex items-center rounded-full font-semibold whitespace-nowrap ring-1 ring-inset ${sizing} ${STYLES[label]}`}
    >
      {ANSWER[label]}
    </span>
  )
}
