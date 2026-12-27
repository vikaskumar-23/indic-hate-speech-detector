import { Link, NavLink, Outlet, ScrollRestoration } from 'react-router'
import { ThemeToggle } from './ThemeToggle'

const navClass = ({ isActive }: { isActive: boolean }) =>
  `rounded-sm px-1 pb-1 border-b-2 transition-colors ${
    isActive ? 'border-accent text-ink' : 'border-transparent text-muted hover:text-ink'
  }`

export function Layout() {
  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main"
        className="sr-only rounded bg-surface px-3 py-2 focus:not-sr-only focus:absolute focus:top-2 focus:left-2"
      >
        Skip to content
      </a>
      <header className="border-b-4 border-ink">
        <div className="mx-auto flex max-w-6xl flex-wrap items-end justify-between gap-x-8 gap-y-3 px-5 pt-6 pb-2">
          <Link
            to="/"
            className="stretch-wide flex items-center gap-2 text-xl font-semibold tracking-tight"
          >
            <img src="/favicon.svg" alt="" width="28" height="28" />
            Indic Hate Speech Detector
          </Link>
          <div className="flex items-end gap-4">
            <nav aria-label="Main" className="flex gap-6 text-lg font-medium">
              <NavLink to="/" end className={navClass}>
                Check comments
              </NavLink>
              <NavLink to="/model-card" className={navClass}>
                How good is it?
              </NavLink>
            </nav>
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-5 py-10 sm:py-14">
        <Outlet />
      </main>
      <footer className="border-t border-rule">
        <p className="mx-auto max-w-6xl px-5 py-6 text-sm text-muted">
          Built by Vikas Kumar. Scores are a guide for human moderators, not verdicts about people.{' '}
          <Link to="/privacy" className="font-medium text-accent underline underline-offset-2">
            Terms and privacy
          </Link>
        </p>
      </footer>
      <ScrollRestoration />
    </div>
  )
}
