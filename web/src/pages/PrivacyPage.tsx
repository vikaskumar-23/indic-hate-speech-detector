import type { ReactNode } from 'react'
import { ExternalLink, GOOGLE_PRIVACY, YOUTUBE_TERMS } from '../components/ExternalLink'

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-xl font-semibold">{title}</h2>
      {children}
    </section>
  )
}

/** What YouTube's developer policies ask for, in plain words. Every sentence matches the code. */
export function PrivacyPage() {
  return (
    <article className="max-w-prose space-y-8">
      <header className="space-y-3">
        <h1 className="stretch-wide text-4xl font-semibold">Terms and privacy</h1>
        <p className="text-muted">Last updated 27 December 2026</p>
      </header>

      <Section title="YouTube">
        <p>
          The video scan uses YouTube API Services to read the title and the public comments of a
          video. By scanning a video you agree to be bound by the{' '}
          <ExternalLink href={YOUTUBE_TERMS}>YouTube Terms of Service</ExternalLink>. How Google
          handles data is in the{' '}
          <ExternalLink href={GOOGLE_PRIVACY}>Google Privacy Policy</ExternalLink>.
        </p>
        <p>The labels and scores come from this site&rsquo;s own model, not from YouTube.</p>
      </Section>

      <Section title="What this site does with your data">
        <ul className="list-disc space-y-2 pl-5">
          <li>There are no accounts, no ads, no visitor statistics and no database.</li>
          <li>Comments you type are sent to the server, scored and not saved.</li>
          <li>
            The result of a video scan stays in the server&rsquo;s memory and is reused for 10
            minutes. It is removed when a later scan is saved or the server restarts. The
            server&rsquo;s log notes the video&rsquo;s id and how many comments were scanned and
            flagged, not their text.
          </li>
          <li>
            Your network address (IP) stays in the server&rsquo;s memory to limit how many videos
            one visitor scans. It is gone when the server restarts.
          </li>
          <li>
            Your browser remembers whether you chose the light or dark theme. Until you close the
            tab, it also remembers how far you scrolled on each page and when it last reloaded an
            outdated page. The site sets no cookies.
          </li>
        </ul>
      </Section>

      <Section title="Who else is involved">
        <p>
          The site runs on Vercel, which handles every request and keeps its own technical logs.
          Google receives the id of the video you scan, from this server and not from your browser.
          Your data is not sold or given to anyone else.
        </p>
      </Section>
    </article>
  )
}
