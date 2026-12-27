import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, withModel } from './client'

describe('withModel', () => {
  it('leaves the path alone without a model and adds an encoded query with one', () => {
    expect(withModel('/api/predict')).toBe('/api/predict')
    expect(withModel('/api/predict', 'muril v3')).toBe('/api/predict?model=muril%20v3')
  })
})

describe('a refusal by the host', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('tells the visitor to wait when the host refuses a text check', async () => {
    vi.stubGlobal('fetch', async () =>
      Response.json({ error: { code: '429', message: 'Too Many Requests' } }, { status: 429 }),
    )
    await expect(api.predict(['hello'])).rejects.toMatchObject({
      message: 'Too many requests from your network. Try again in a few minutes.',
    })
  })
})
