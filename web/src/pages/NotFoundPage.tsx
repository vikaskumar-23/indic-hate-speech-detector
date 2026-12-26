import { Link } from 'react-router'

export function NotFoundPage() {
  return (
    <div className="space-y-4">
      <h1 className="stretch-wide text-4xl font-semibold">Page not found</h1>
      <p className="text-lg text-muted">
        There is nothing at this address.{' '}
        <Link to="/" className="font-medium text-accent underline underline-offset-2">
          Go to Check comments
        </Link>
      </p>
    </div>
  )
}
