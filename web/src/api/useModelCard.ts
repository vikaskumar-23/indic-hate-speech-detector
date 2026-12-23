import { useEffect, useState } from 'react'
import { api } from './client'
import type { ModelCard } from './types'

type State =
  { status: 'loading' } | { status: 'ready'; data: ModelCard } | { status: 'error'; error: unknown }

// The reports only change with a new deployment, so one request per page load is enough.
let request: Promise<ModelCard> | null = null

export function useModelCard(): State {
  const [state, setState] = useState<State>({ status: 'loading' })
  useEffect(() => {
    let active = true
    request ??= api.modelCard()
    request.then(
      (data) => active && setState({ status: 'ready', data }),
      (error: unknown) => {
        request = null
        if (active) setState({ status: 'error', error })
      },
    )
    return () => {
      active = false
    }
  }, [])
  return state
}
