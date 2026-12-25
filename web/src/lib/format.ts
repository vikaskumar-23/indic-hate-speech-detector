const numberFormat = new Intl.NumberFormat('en-IN')

export const formatCount = (value: number) => numberFormat.format(value)

/** 0.8734 -> "87.3%" */
export const formatPercent = (fraction: number, digits = 1) =>
  `${(fraction * 100).toFixed(digits)}%`

/** F1 and similar scores are shown as 0.873. */
export const formatScore = (value: number) => value.toFixed(3)

export const formatSeconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`

export const formatMs = (ms: number) => (ms < 10 ? ms.toFixed(1) : Math.round(ms).toString())
