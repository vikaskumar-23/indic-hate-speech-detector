import { formatPercent } from '../lib/format'

/** P(hate) on a 0–100% track, with a tick where the decision threshold sits. */
export function ScoreBar({ probability, threshold }: { probability: number; threshold: number }) {
  const flagged = probability >= threshold
  return (
    <div className="w-full">
      <div className="flex items-baseline justify-between text-sm text-muted">
        <span>Hate score</span>
        <span className="text-base font-semibold text-ink tabular-nums">
          {formatPercent(probability)}
        </span>
      </div>
      <div
        className="relative mt-1.5 h-3 rounded-full bg-wash"
        role="meter"
        aria-label="Hate score"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(probability * 100)}
        aria-valuetext={`${formatPercent(probability)}, flagged at ${formatPercent(threshold)} or more`}
      >
        <div
          className={`h-full rounded-full ${flagged ? 'bg-hate' : 'bg-clean'}`}
          style={{ width: `${Math.max(probability * 100, 1)}%` }}
        />
        <div
          className="absolute -top-1 -bottom-1 w-0.5 bg-ink"
          style={{ left: `${threshold * 100}%` }}
          aria-hidden="true"
        />
      </div>
      <p className="mt-1.5 text-sm text-muted">
        Comments scoring {formatPercent(threshold)} or more are flagged. The cut-off was tuned on
        validation data.
      </p>
    </div>
  )
}
