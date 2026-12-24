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
const GREYS = ['#5a5f6b', '#9aa0ab', '#c4c8cf']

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
    run === metrics.primary_model ? '#2340a8' : GREYS[others.indexOf(run) % GREYS.length]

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
          <CartesianGrid vertical={false} stroke="#e6e8ec" />
          <XAxis dataKey="name" tickLine={false} axisLine={{ stroke: '#d9dbe0' }} />
          <YAxis domain={[0.4, 1]} tickCount={7} tickLine={false} axisLine={false} width={40} />
          <Tooltip cursor={{ fill: '#f0f1f4' }} />
          <Legend
            wrapperStyle={{ fontSize: 14 }}
            formatter={(value: string) => <span style={{ color: '#1a1c23' }}>{value}</span>}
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
