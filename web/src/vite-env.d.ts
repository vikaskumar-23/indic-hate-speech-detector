/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the API. Empty when the API serves this app from the same origin. */
  readonly VITE_API_BASE_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
