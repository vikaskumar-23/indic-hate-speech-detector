import { useEffect, useState, type ReactNode } from 'react'
import { api } from '../api/client'
import { useModelCard } from '../api/useModelCard'
import type {
  BinaryReport,
  GroupScore,
  HindiAudit,
  Metrics,
  ModelCard,
  ModelChoice,
  ModelsResponse,
  Parity,
  SplitReport,
} from '../api/types'
import { ConfusionMatrix } from '../components/charts/ConfusionMatrix'
import { LanguageBarChart } from '../components/charts/LanguageBarChart'
import { ScrollRegion } from '../components/ScrollRegion'
import { ErrorNotice, Loading } from '../components/StatusMessages'
import { DATA_SOURCES, familyName, modelName } from '../lib/catalog'
import { formatCount, formatMs, formatPercent, formatScore } from '../lib/format'

/** A detail section, closed until asked for, so the plain answers come first. */
function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="group border-t border-rule py-2">
      <summary className="cursor-pointer py-3 text-xl font-semibold marker:text-muted">
        {title}
      </summary>
      <div className="space-y-4 pt-2 pb-6">{children}</div>
    </details>
  )
}

/** Plain questions with a large answer, from the served model's test numbers. */
function QuickAnswers({ card }: { card: ModelCard }) {
  const served = card.threshold_sensitivity?.served_threshold_change?.test.new
  const metrics = card.metrics
  if (!served || !metrics) return null
  const muril = metrics.models['muril-v2']?.test.overall.macro_f1
  const xlmr = metrics.models['xlmr-v2']?.test.overall.macro_f1
  const answers = [
    {
      q: 'How often does it flag a normal comment?',
      a: formatPercent(served.all.normal_flagged_pct / 100, 0),
      more: `About 1 in ${Math.round(100 / served.all.normal_flagged_pct)}. English is the worst at ${formatPercent(served.en.normal_flagged_pct / 100, 0)}.`,
    },
    {
      q: 'How many hateful or offensive comments does it find?',
      a: formatPercent(served.all.hate_recall, 0),
      more: `It misses about ${formatPercent(1 - served.all.hate_recall, 0)}; English misses the most (${formatPercent(1 - served.en.hate_recall, 0)}).`,
    },
    {
      q: 'When it flags a comment, how often is that right?',
      a: formatPercent(served.all.hate_precision, 0),
      more: `Measured on ${formatCount(metrics.test_set.rows)} test comments it never saw.`,
    },
    {
      q: 'Is this the best model?',
      a: 'Too close to call',
      more:
        muril && xlmr
          ? `XLM-R scores ${formatScore(xlmr)} and MuRIL ${formatScore(muril)} on the test set, within noise. MuRIL was chosen on validation data.`
          : 'MuRIL was chosen on validation data.',
    },
  ]
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {answers.map(({ q, a, more }) => (
        <div key={q} className="rounded-xl border border-rule bg-surface p-5">
          <h2 className="font-semibold">{q}</h2>
          <p className="stretch-wide mt-2 text-4xl font-semibold">{a}</p>
          <p className="mt-2 text-muted">{more}</p>
        </div>
      ))}
    </div>
  )
}

const cell = 'px-3 py-2 tabular-nums'
const headCell = 'px-3 py-2 font-medium text-muted'

function Headline({ metrics }: { metrics: Metrics }) {
  const primary = metrics.models[metrics.primary_model]
  const overall = primary.test.overall
  const items = [
    { label: 'Macro-F1', value: formatScore(overall.macro_f1) },
    { label: 'Hate precision', value: formatScore(overall.hate_precision) },
    { label: 'Hate recall', value: formatScore(overall.hate_recall) },
  ]
  return (
    <dl className="grid max-w-3xl grid-cols-3 gap-6 border-y border-rule py-6">
      {items.map((item) => (
        <div key={item.label}>
          <dt className="text-muted">{item.label}</dt>
          <dd className="stretch-wide mt-1 text-4xl font-semibold tabular-nums sm:text-5xl">
            {item.value}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function ComparisonTable({ metrics }: { metrics: Metrics }) {
  const languages = Object.entries(metrics.languages) as [keyof Metrics['languages'], string][]
  return (
    <ScrollRegion label="Model comparison">
      <table className="w-full min-w-[42rem] text-left">
        <caption className="pb-2 text-left text-sm text-muted">
          Test macro-F1 by language. Every model&apos;s threshold was tuned on validation data.
        </caption>
        <thead className="border-b border-rule">
          <tr>
            <th scope="col" className={headCell}>
              Model
            </th>
            <th scope="col" className={`${headCell} text-right`}>
              Overall
            </th>
            {languages.map(([code, name]) => (
              <th key={code} scope="col" className={`${headCell} text-right`}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {metrics.comparison.map((run) => {
            const test = metrics.models[run].test
            const primary = run === metrics.primary_model
            return (
              <tr key={run} className={`border-b border-rule/70 ${primary ? 'font-semibold' : ''}`}>
                <th scope="row" className="px-3 py-2 font-normal">
                  {modelName(run)}
                  {primary && <span className="ml-2 text-sm text-accent">deployed</span>}
                </th>
                <td className={`${cell} text-right`}>{formatScore(test.overall.macro_f1)}</td>
                {languages.map(([code]) => (
                  <td key={code} className={`${cell} text-right`}>
                    {formatScore(test.by_language[code].macro_f1)}
                  </td>
                ))}
              </tr>
            )
          })}
        </tbody>
      </table>
    </ScrollRegion>
  )
}

function HindiFix({ metrics, audit }: { metrics: Metrics; audit: HindiAudit | null }) {
  const fix = metrics.hindi_fix
  const families = Object.entries(fix.models)
  if (families.length === 0)
    return <p className="text-muted">No before/after runs in this report.</p>
  return (
    <>
      <div className="max-w-prose space-y-3">
        <p>
          The original Hindi file mixed two public datasets with broken labels and a third of rows
          of unknown origin.
          {audit && (
            <>
              {' '}
              An AI first pass judged <strong>
                {formatPercent(audit.v1_audit.error_rate, 0)}
              </strong>{' '}
              of {audit.v1_audit.n} sampled rows mislabelled.
              {audit.v1_author_recheck && (
                <>
                  {' '}
                  The author checked {audit.v1_author_recheck.n} of them, with that label
                  preselected: {audit.v1_author_recheck.original_label_errors} (
                  {formatPercent(audit.v1_author_recheck.original_error_rate, 0)}) were wrong in the
                  original file.
                </>
              )}{' '}
              The Hindi data was rebuilt from the original releases with their official labels; the
              same first pass on {audit.v2_audit.n} rebuilt rows found{' '}
              {formatPercent(audit.v2_audit.error_rate, 0)} wrong.
            </>
          )}
        </p>
        <p className="text-sm text-muted">
          Both versions are scored on the same clean Hindi test rows ({formatCount(fix.test_rows)}{' '}
          comments). The last column is what the old setup would have reported on its own noisy test
          split.
        </p>
      </div>
      <ScrollRegion label="Hindi before and after">
        <table className="w-full min-w-[36rem] text-left">
          <thead className="border-b border-rule">
            <tr>
              <th scope="col" className={headCell}>
                Model
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Original data
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Rebuilt data
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Original, on old test
              </th>
            </tr>
          </thead>
          <tbody>
            {families.map(([family, entry]) => (
              <tr key={family} className="border-b border-rule/70">
                <th scope="row" className="px-3 py-2 font-normal">
                  {familyName(family)}
                </th>
                <td className={`${cell} text-right`}>{formatScore(entry.before.all.macro_f1)}</td>
                <td className={`${cell} text-right font-semibold`}>
                  {formatScore(entry.after.all.macro_f1)}
                </td>
                <td className={`${cell} text-right text-muted`}>
                  {formatScore(entry.before_on_original_hindi_test.macro_f1)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollRegion>
    </>
  )
}

function ErrorsSection({ report, threshold }: { report: BinaryReport; threshold: number }) {
  const [[tn, fp], [fn, tp]] = report.confusion
  return (
    <div className="grid gap-8 lg:grid-cols-[auto_1fr]">
      <ConfusionMatrix report={report} />
      <div className="max-w-prose space-y-3">
        <p>
          With the threshold at {formatPercent(threshold)}, {formatCount(fp)} of{' '}
          {formatCount(tn + fp)} clean comments were flagged (false positives, which silence people)
          and {formatCount(fn)} of {formatCount(fn + tp)} hateful comments were missed (false
          negatives, which let abuse through).
        </p>
        <p className="text-muted">
          A moderator reviewing flagged comments sees mostly real problems, but should expect some
          misses; sorting by hate score puts the clearest cases first.
        </p>
      </div>
    </div>
  )
}

function Compression({ parity }: { parity: Parity }) {
  const rows = [
    { key: 'pytorch_fp32', name: 'PyTorch, fp32' },
    { key: 'onnx_fp32', name: 'ONNX Runtime, fp32' },
    { key: 'onnx_int8', name: 'ONNX Runtime, INT8 (deployed)' },
  ] as const
  const agreement = parity.agreement.onnx_int8_vs_pytorch
  return (
    <>
      <ScrollRegion label="Compression results">
        <table className="w-full min-w-[44rem] text-left">
          <caption className="pb-2 text-left text-sm text-muted">
            CPU latency in milliseconds per request, measured on {parity.hardware.cpu} with{' '}
            {parity.hardware.threads} threads.
          </caption>
          <thead className="border-b border-rule">
            <tr>
              <th scope="col" className={headCell}>
                Variant
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Size (MB)
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                p50 / p95, 1 comment
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                p50 / p95, 64 comments
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Comments/s
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Test macro-F1
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ key, name }) => {
              const v = parity.variants[key]
              return (
                <tr key={key} className="border-b border-rule/70">
                  <th scope="row" className="px-3 py-2 font-normal">
                    {name}
                  </th>
                  <td className={`${cell} text-right`}>{Math.round(v.size_mb)}</td>
                  <td className={`${cell} text-right`}>
                    {formatMs(v.latency_ms.batch_1.p50)} / {formatMs(v.latency_ms.batch_1.p95)}
                  </td>
                  <td className={`${cell} text-right`}>
                    {formatMs(v.latency_ms.batch_64.p50)} / {formatMs(v.latency_ms.batch_64.p95)}
                  </td>
                  <td className={`${cell} text-right`}>{Math.round(v.comments_per_second)}</td>
                  <td className={`${cell} text-right`}>{formatScore(v.test_macro_f1)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </ScrollRegion>
      {agreement && (
        <p className="max-w-prose text-muted">
          The INT8 model gives the same label as the PyTorch model on{' '}
          {agreement.label_agreement_pct.toFixed(2)}% of the {formatCount(parity.test_rows)} test
          comments.
        </p>
      )}
    </>
  )
}

function DataSection({ metrics, split }: { metrics: Metrics; split: SplitReport | null }) {
  return (
    <>
      <p className="max-w-prose">{metrics.label_definition}</p>
      <ScrollRegion label="Data sources">
        <table className="w-full min-w-[44rem] text-left">
          <thead className="border-b border-rule">
            <tr>
              <th scope="col" className={headCell}>
                Source
              </th>
              <th scope="col" className={headCell}>
                Language
              </th>
              <th scope="col" className={headCell}>
                Counted as hateful or offensive
              </th>
              <th scope="col" className={headCell}>
                Licence
              </th>
              <th scope="col" className={`${headCell} text-right`}>
                Rows used
              </th>
            </tr>
          </thead>
          <tbody>
            {DATA_SOURCES.map((source) => (
              <tr key={source.id} className="border-b border-rule/70 align-top">
                <th scope="row" className="px-3 py-2 font-normal">
                  <a href={source.url} className="text-accent underline underline-offset-2">
                    {source.name}
                  </a>
                </th>
                <td className="px-3 py-2">{source.language}</td>
                <td className="px-3 py-2 text-muted">{source.positive}</td>
                <td className="px-3 py-2 text-muted">{source.licence}</td>
                <td className={`${cell} text-right`}>
                  {split ? formatCount(split.rows_by_source[source.id] ?? 0) : ''}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollRegion>
      {split && (
        <p className="max-w-prose text-muted">
          Splits are {formatCount(split.split_totals.train)} train,{' '}
          {formatCount(split.split_totals.val)} validation and{' '}
          {formatCount(split.split_totals.test)} test comments. Every copy of a text, including
          copies that differ only in case, punctuation or links, lands in the same split; a plain
          random split would have put{' '}
          {formatCount(
            split.naive_split_counterfactual.exact_in_train +
              split.naive_split_counterfactual.normalised_in_train,
          )}{' '}
          test comments into training as well.
        </p>
      )}
    </>
  )
}

const LIMITATIONS = [
  'Built to help human moderators decide what to review first, not to ban or hide content automatically.',
  'The label merges what different datasets call hate, offensive, abusive and profane, so it flags insults and swearing as well as attacks on groups.',
  'Accuracy differs by language, as the table above shows. Hindi and Marathi share a script, so the app reports the script it sees, not the language.',
  'Hindi and Marathi typed in English letters are not learned by the served model: its training data has almost none, so ignore those scores. A newer model that learns them is compared under “Newer models”; it misses the project’s go-live rule because it loses some English accuracy. Sarcasm, reclaimed slurs and dialects are weak spots too.',
  'Labels come from public datasets with their own annotators and biases. Several are licensed for non-commercial use only.',
  'The published CNERG model predicts “abusive”, a different label, and may have seen some of the same public data in training, so its row is a reference point, not a fair contest.',
]

const GROUP_NAMES: [string, string][] = [
  ['v2_test_en', 'English'],
  ['v2_test_hi', 'Hindi'],
  ['v2_test_mr', 'Marathi'],
  ['v2_test_bn', 'Bengali'],
  ['romanised', 'Hindi or Urdu in English letters'],
  ['short_1_to_5_words', 'Comments of 1 to 5 words'],
]

function versionName(version: string, choices: ModelChoice[]): string {
  const listed = choices.find((m) => m.version === version)
  // a single bundle without MODELS is labelled with its version string, which says little
  if (listed && listed.label !== listed.version) return listed.label
  if (version.startsWith('muril-v2')) return 'MuRIL v2 (live now)'
  if (version.includes('v3synnohx')) return 'XLM-R v3, without HateXplain'
  if (version.includes('xlmr') && version.includes('v3')) return 'XLM-R v3'
  if (version.includes('muril') && version.includes('v3')) return 'MuRIL v3'
  return version
}

/** Candidate models next to the served one, each 8-bit at its own threshold, on the same rows. */
function NewerModels() {
  const [data, setData] = useState<ModelsResponse | null>(null)
  useEffect(() => {
    api.models().then(setData, () => setData(null))
  }, [])
  const versions = data ? Object.keys(data.scores) : []
  if (!data || versions.length < 2) {
    return <p className="text-muted">No other model has been compared on this deployment yet.</p>
  }
  const cell = (version: string, group: string) => data.scores[version][group] as GroupScore
  return (
    <div className="space-y-3">
      <p className="max-w-prose">
        The same held-out comments, scored by each model in its 8-bit serving form at its own
        cut-off chosen on validation. Each cell: the score (macro-F1) and, below it, how often a
        normal comment is flagged.
      </p>
      <ScrollRegion label="Model comparison">
        <table className="w-full min-w-[36rem] text-sm">
          <thead>
            <tr className="text-left">
              <th scope="col" className="py-2 pr-4 font-medium">
                Comments
              </th>
              {versions.map((v) => (
                <th key={v} scope="col" className="py-2 pr-4 font-medium">
                  {versionName(v, data.models)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {GROUP_NAMES.map(([group, name]) => (
              <tr key={group} className="border-t border-rule">
                <th scope="row" className="py-2 pr-4 text-left font-normal">
                  {name}
                  <span className="block text-muted tabular-nums">
                    {formatCount(cell(versions[0], group).rows)} comments
                  </span>
                </th>
                {versions.map((v) => (
                  <td key={v} className="py-2 pr-4 tabular-nums">
                    {formatScore(cell(v, group).macro_f1)}
                    <span className="block text-muted">
                      {formatPercent(cell(v, group).normal_flagged_pct / 100, 1)} flagged
                    </span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollRegion>
      <p className="max-w-prose text-sm text-muted">
        The newer models were trained with Hindi and Urdu typed in English letters added. A rule
        written before their results requires that no language lose more than 0.01, and English
        loses more, so{' '}
        {data.models.length > 1
          ? 'which one is the default is the author’s choice; the others can be picked on the Check comments page.'
          : 'they are not served yet.'}
      </p>
    </div>
  )
}

function Card({ card }: { card: ModelCard }) {
  const { metrics } = card
  if (!metrics) {
    return <p className="text-lg">No evaluation report is bundled with this deployment yet.</p>
  }
  const primary = metrics.models[metrics.primary_model]
  if (!primary) {
    return <p className="text-lg">The report does not include the deployed model yet.</p>
  }
  return (
    <div className="space-y-10">
      <QuickAnswers card={card} />
      <div>
        <p className="mb-2 max-w-prose text-muted">
          {modelName(metrics.primary_model)} (google/muril-base-cased), served as an 8-bit model.
          Every number comes from {formatCount(metrics.test_set.rows)} held-out test comments that
          played no part in training or in choosing the cut-off. Open a section for details.
        </p>
        <Section title="Scores per language">
          <Headline metrics={metrics} />
        </Section>
        <Section title="How it compares">
          <LanguageBarChart metrics={metrics} />
          <ComparisonTable metrics={metrics} />
        </Section>
        <Section title="Hindi before and after the data fix">
          <HindiFix metrics={metrics} audit={card.hindi_audit} />
        </Section>
        <Section title="Where it goes wrong">
          <ErrorsSection report={primary.test.overall} threshold={primary.threshold} />
        </Section>
        <Section title="Compression for CPU serving">
          {card.parity ? (
            <Compression parity={card.parity} />
          ) : (
            <p className="text-muted">
              The compression report is not bundled with this deployment.
            </p>
          )}
        </Section>
        <Section title="Newer models">
          <NewerModels />
        </Section>
        <Section title="Data and labels">
          <DataSection metrics={metrics} split={card.split_report} />
        </Section>
      </div>
      <section className="space-y-3">
        <h2 className="head-rule stretch-wide text-2xl font-semibold">What it cannot do</h2>
        <ul className="max-w-prose list-disc space-y-2 pl-5">
          {LIMITATIONS.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  )
}

export function ModelCardPage() {
  const state = useModelCard()
  return (
    <article className="space-y-8">
      <h1 className="stretch-wide text-3xl font-semibold sm:text-4xl">How good is it?</h1>
      <p className="max-w-prose text-lg">
        I wanted to scan a YouTube video&rsquo;s comments for hate in English, Hindi, Marathi and
        Bengali. I didn&rsquo;t find a ready tool that did all four, so I built one. It flags
        comments that are hateful or offensive for a person to review; it does not remove anything.
      </p>
      {state.status === 'loading' && <Loading>Loading the evaluation report…</Loading>}
      {state.status === 'error' && <ErrorNotice error={state.error} />}
      {state.status === 'ready' && <Card card={state.data} />}
    </article>
  )
}
