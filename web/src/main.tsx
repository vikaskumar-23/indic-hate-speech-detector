import '@fontsource-variable/anek-latin/standard.css'
import '@fontsource-variable/anek-devanagari/standard.css'
import '@fontsource-variable/anek-bangla/standard.css'
import './index.css'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createBrowserRouter, RouterProvider } from 'react-router'
import { Layout } from './components/Layout'
import { AnalyzePage } from './pages/AnalyzePage'
import { NotFoundPage } from './pages/NotFoundPage'
import { PrivacyPage } from './pages/PrivacyPage'

const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: '/', element: <AnalyzePage /> },
      {
        path: '/model-card',
        // Charts are only needed here, so the Analyze page loads without them.
        lazy: () => import('./pages/ModelCardPage').then((m) => ({ Component: m.ModelCardPage })),
      },
      { path: '/privacy', element: <PrivacyPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])

const root = document.getElementById('root')
if (!root) throw new Error('Missing #root element')

createRoot(root).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
)
