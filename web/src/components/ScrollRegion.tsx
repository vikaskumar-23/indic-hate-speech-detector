import type { ReactNode } from 'react'

/** A horizontally scrollable wrapper for wide tables. It takes keyboard focus so people
 * who cannot use a mouse or touch can scroll it with the arrow keys. */
export function ScrollRegion({
  label,
  className = '',
  children,
}: {
  label: string
  className?: string
  children: ReactNode
}) {
  return (
    <div role="region" aria-label={label} tabIndex={0} className={`overflow-x-auto ${className}`}>
      {children}
    </div>
  )
}
