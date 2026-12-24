import type { Script, YouTubeResponse } from '../api/types'
import { formatCount, formatPercent, formatSeconds } from '../lib/format'

const SCRIPTS: { script: Script; className: string }[] = [
  { script: 'Latin', className: 'bg-ink' },
  { script: 'Devanagari', className: 'bg-ink/65' },
  { script: 'Bengali', className: 'bg-ink/40' },
  { script: 'Other', className: 'bg-ink/15' },
]

export function VideoSummary({ scan }: { scan: YouTubeResponse }) {
  const { summary } = scan
  const seconds = formatSeconds(summary.fetch_ms + summary.inference_ms)
  const scripts = SCRIPTS.filter(({ script }) => (summary.by_script[script] ?? 0) > 0)

  return (
    <section aria-labelledby="video-title" className="space-y-6">
      <div>
        <h2 id="video-title" className="head-rule stretch-wide text-2xl font-semibold">
          <a
            href={`https://www.youtube.com/watch?v=${scan.video_id}`}
            target="_blank"
            rel="noreferrer"
            className="underline-offset-4 hover:underline"
          >
            {scan.title}
          </a>
        </h2>
        <p className="mt-1 text-muted">
          {formatCount(summary.total)} comments scanned in {seconds}
          {scan.cached
            ? ', from a scan in the last 10 minutes.'
            : ` (${formatSeconds(summary.fetch_ms)} fetching, ${formatSeconds(summary.inference_ms)} scoring).`}
        </p>
      </div>

      {scan.stopped_early && (
        <p role="note" className="max-w-prose rounded-lg border border-rule bg-surface p-4">
          Scoring stopped after the first {formatCount(summary.total)} comments to stay within the
          server&rsquo;s time limit. Scan fewer comments to see a complete result.
        </p>
      )}
      {summary.total === 0 ? (
        <p className="text-lg">This video has no public comments to scan yet.</p>
      ) : (
        <div className="grid gap-8 sm:grid-cols-2">
          <div>
            <p className="text-5xl font-semibold tabular-nums">{summary.hate_pct.toFixed(1)}%</p>
            <p className="mt-1 text-muted">
              flagged as hateful or offensive: {formatCount(summary.hate_count)} of{' '}
              {formatCount(summary.total - summary.no_text_count)} scored comments
              {summary.no_text_count > 0 &&
                ` (${formatCount(summary.no_text_count)} had no text to check, such as only emoji or links)`}
            </p>
            <div className="mt-3 h-2 rounded-full bg-wash" aria-hidden="true">
              <div
                className="h-full rounded-full bg-hate"
                style={{ width: `${summary.hate_pct}%` }}
              />
            </div>
          </div>
          <div>
            <h3 className="font-medium">Comments by script</h3>
            <div className="mt-3 flex h-3 overflow-hidden rounded-full" aria-hidden="true">
              {scripts.map(({ script, className }) => (
                <div
                  key={script}
                  className={className}
                  style={{ width: `${(100 * (summary.by_script[script] ?? 0)) / summary.total}%` }}
                />
              ))}
            </div>
            <ul className="mt-3 space-y-1">
              {scripts.map(({ script, className }) => {
                const count = summary.by_script[script] ?? 0
                return (
                  <li key={script} className="flex items-center gap-2 text-sm">
                    <span className={`size-3 rounded-sm ${className}`} aria-hidden="true" />
                    <span className="w-24">{script}</span>
                    <span className="tabular-nums text-muted">
                      {formatCount(count)} ({formatPercent(count / summary.total, 0)})
                    </span>
                  </li>
                )
              })}
            </ul>
          </div>
        </div>
      )}
    </section>
  )
}
