import { useModelCard } from '../api/useModelCard'
import { LanguageScores } from '../components/LanguageScores'
import { Tabs } from '../components/Tabs'
import { TextAnalyzer } from '../components/TextAnalyzer'
import { YouTubeScanner } from '../components/YouTubeScanner'

export function AnalyzePage() {
  const card = useModelCard()
  const metrics = card.status === 'ready' ? card.data.metrics : null
  return (
    <div className="space-y-10">
      <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_20rem] lg:items-end lg:gap-16">
        <div className="max-w-4xl space-y-4">
          <h1 className="stretch-wide text-4xl leading-[1.15] font-medium text-balance sm:text-5xl">
            Check comments in English, <span lang="hi">हिन्दी</span>, <span lang="mr">मराठी</span>{' '}
            and <span lang="bn">বাংলা</span>
          </h1>
          <p className="max-w-prose text-lg text-muted">
            A fine-tuned MuRIL model scores each comment for hateful or offensive content. It is
            meant to help moderators decide what to look at first, not to make the decision for
            them.
          </p>
        </div>
        {metrics && <LanguageScores metrics={metrics} />}
      </div>
      <Tabs
        label="What to check"
        tabs={[
          { id: 'text', label: 'Text', panel: <TextAnalyzer metrics={metrics} /> },
          { id: 'youtube', label: 'YouTube video', panel: <YouTubeScanner /> },
        ]}
      />
    </div>
  )
}
