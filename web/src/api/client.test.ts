import { describe, expect, it } from 'vitest'
import { withModel } from './client'

describe('withModel', () => {
  it('leaves the path alone without a model and adds an encoded query with one', () => {
    expect(withModel('/api/predict')).toBe('/api/predict')
    expect(withModel('/api/predict', 'muril v3')).toBe('/api/predict?model=muril%20v3')
  })
})
