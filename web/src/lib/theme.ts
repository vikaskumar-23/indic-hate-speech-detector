// The theme lives in <html data-theme>. index.html sets it before the first paint (same rules as
// resolveTheme) so a dark-mode visitor never sees a white flash.
export type Theme = 'light' | 'dark'
export const THEME_KEY = 'theme'

/** A stored choice wins; otherwise follow the system setting. */
export function resolveTheme(stored: string | null, systemDark: boolean): Theme {
  if (stored === 'light' || stored === 'dark') return stored
  return systemDark ? 'dark' : 'light'
}

export const toggledTheme = (theme: Theme): Theme => (theme === 'dark' ? 'light' : 'dark')

export function applyTheme(theme: Theme, remember: boolean): void {
  document.documentElement.dataset.theme = theme
  if (remember) localStorage.setItem(THEME_KEY, theme)
}
