import type { ReactNode } from 'react'

export const YOUTUBE_TERMS = 'https://www.youtube.com/t/terms'
export const GOOGLE_PRIVACY = 'https://policies.google.com/privacy'

export function ExternalLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="font-medium text-accent underline underline-offset-2"
    >
      {children}
    </a>
  )
}
