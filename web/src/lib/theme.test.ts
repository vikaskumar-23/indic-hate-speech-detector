import { describe, expect, it } from 'vitest'
import { resolveTheme, toggledTheme } from './theme'

describe('resolveTheme', () => {
  it('follows the system until the visitor chooses', () => {
    expect(resolveTheme(null, true)).toBe('dark')
    expect(resolveTheme(null, false)).toBe('light')
  })

  it('keeps a stored choice over the system setting', () => {
    expect(resolveTheme('light', true)).toBe('light')
    expect(resolveTheme('dark', false)).toBe('dark')
  })

  it('ignores a stored value it does not recognise', () => {
    expect(resolveTheme('sepia', true)).toBe('dark')
  })
})

describe('toggledTheme', () => {
  it('switches between the two themes', () => {
    expect(toggledTheme('light')).toBe('dark')
    expect(toggledTheme('dark')).toBe('light')
  })
})
