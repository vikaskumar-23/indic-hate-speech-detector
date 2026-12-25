import { Moon, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'
import { THEME_KEY, applyTheme, resolveTheme, toggledTheme, type Theme } from '../lib/theme'

export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(
    () => (document.documentElement.dataset.theme as Theme | undefined) ?? 'light',
  )

  // Until the visitor chooses, keep following the system if it changes.
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const onChange = () => {
      if (localStorage.getItem(THEME_KEY)) return
      const next = resolveTheme(null, media.matches)
      applyTheme(next, false)
      setTheme(next)
    }
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])

  const next = toggledTheme(theme)
  return (
    <button
      type="button"
      onClick={() => {
        applyTheme(next, true)
        setTheme(next)
      }}
      aria-label={`Switch to ${next} mode`}
      className="inline-flex size-11 items-center justify-center rounded-lg text-muted transition-colors hover:bg-wash hover:text-ink"
    >
      {theme === 'dark' ? (
        <Sun className="size-[18px]" strokeWidth={1.5} aria-hidden="true" />
      ) : (
        <Moon className="size-[18px]" strokeWidth={1.5} aria-hidden="true" />
      )}
    </button>
  )
}
