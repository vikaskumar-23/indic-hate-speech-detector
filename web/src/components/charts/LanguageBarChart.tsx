import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Metrics } from '../../api/types'
import { modelName } from '../../lib/catalog'

// The primary model gets the accent; the others are neutral greys (red and green mean labels).
// CSS variables, so the chart follows the light or dark theme.
const GREYS = ['var(--color-chart-2)', 'var(--color-chart-3)', 'var(--color-chart-4)']

export function LanguageBarChart({ metrics }: { metrics: Metrics }) {
  const runs = metrics.comparison
  const groups = [
    { key: 'overall', name: 'Overall' },
    ...Object.entries(metrics.languages).map(([key, name]) => ({ key, name })),
  ]
  const data = groups.map(({ key, name }) => {
    const row: Record<string, string | number> = { name }
    for (const run of runs) {
      const test = metrics.models[run].test
      const report =
        key === 'overall' ? test.overall : test.by_language[key as keyof typeof test.by_language]
      row[run] = Number(report.macro_f1.toFixed(3))
    }
    return row
  })
  const others = runs.filter((run) => run !== metrics.primary_model)
  const colour = (run: string) =>
    run === metrics.primary_model
      ? 'var(--color-accent)'
      : GREYS[others.indexOf(run) % GREYS.length]

  return (
    <div className="h-80 w-full" aria-hidden="true">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          margin={{ top: 8, right: 8, bottom: 8, left: 0 }}
          barGap={2}
          // The table below carries the same numbers for screen readers, so the chart stays out of the tab order.
          accessibilityLayer={false}
        >
          <CartesianGrid vertical={false} stroke="var(--color-rule)" />
          <XAxis
            dataKey="name"
            tickLine={false}
            axisLine={{ stroke: 'var(--color-rule)' }}
            tick={{ fill: 'var(--color-muted)' }}
          />
          <YAxis
            domain={[0.4, 1]}
            tickCount={7}
            tickLine={false}
            axisLine={false}
            width={40}
            tick={{ fill: 'var(--color-muted)' }}
          />
          <Tooltip
            cursor={{ fill: 'var(--color-wash)' }}
            contentStyle={{
              background: 'var(--color-surface)',
              border: '1px solid var(--color-rule)',
              color: 'var(--color-ink)',
            }}
          />
          <Legend
            wrapperStyle={{ fontSize: 14 }}
            formatter={(value: string) => (
              <span style={{ color: 'var(--color-ink)' }}>{value}</span>
            )}
          />
          {runs.map((run) => (
            <Bar
              key={run}
              dataKey={run}
              name={modelName(run)}
              fill={colour(run)}
              radius={[2, 2, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
