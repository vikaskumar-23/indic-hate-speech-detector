import type { BinaryReport } from '../../api/types'
import { formatCount, formatPercent } from '../../lib/format'

const NAMES = ['Not hate', 'Hate']

/** 2×2 confusion matrix as a table, each cell shaded by its share of its row. */
export function ConfusionMatrix({ report }: { report: BinaryReport }) {
  return (
    <table className="border-separate border-spacing-1 text-center">
      <caption className="pb-2 text-left text-sm text-muted">
        Rows are the true label, columns the prediction. Shading shows each cell&apos;s share of its
        row.
      </caption>
      <thead>
        <tr>
          <td />
          {NAMES.map((name) => (
            <th key={name} scope="col" className="px-3 pb-1 text-sm font-medium text-muted">
              Predicted {name.toLowerCase()}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {report.confusion.map((row, i) => {
          const rowTotal = row[0] + row[1]
          return (
            <tr key={NAMES[i]}>
              <th scope="row" className="pr-3 text-right text-sm font-medium text-muted">
                Actually {NAMES[i].toLowerCase()}
              </th>
              {row.map((count, j) => {
                const share = rowTotal ? count / rowTotal : 0
                return (
                  <td
                    key={j}
                    className="h-24 w-36 rounded-lg tabular-nums"
                    style={{
                      // The ink colour at a strength that follows the share; text flips to the
                      // paper colour on dark cells, in both themes.
                      background: `color-mix(in srgb, var(--color-ink) ${Math.round(6 + share * 84)}%, transparent)`,
                      color: share > 0.45 ? 'var(--color-paper)' : 'var(--color-ink)',
                    }}
                  >
                    <span className="block text-2xl font-semibold">{formatCount(count)}</span>
                    <span className="text-sm">{formatPercent(share)}</span>
                  </td>
                )
              })}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
