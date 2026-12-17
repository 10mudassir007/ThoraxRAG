import { useEffect, useRef, useState } from "react";
import type {
  RagConfidence,
  RagResponse,
  RagSection,
  SectionStats,
} from "../lib/types";
import { getConfidence } from "../lib/api";
import { clamp01, fmtPct, fmtScore, prettyLabel, splitCitations } from "../lib/format";
import { gsap, MOTION_OK, useGSAP } from "../lib/motion";
import { Chips, ReportBlock, Thumbs } from "./ui";

/* ---------- Citations: `[CXR123]` becomes links to the retrieved case cards ---------- */

export function CitedText({ text }: { text: string }) {
  return (
    <>
      {splitCitations(text).map((segment, index) => {
        if (segment.kind === "text") return <span key={index}>{segment.text}</span>;
        return (
          <span key={index}>
            {(segment.ids ?? []).map((id, idIndex) => (
              <a key={`${id}-${idIndex}`} className="cite" href={`#rag-case-${id}`}>
                [{id}]
              </a>
            ))}
          </span>
        );
      })}
    </>
  );
}

/* ---------- Confidence: poll the background judge until it settles ---------- */

const POLL_FIRST_DELAY_MS = 800;
const POLL_INTERVAL_MS = 1500;
const POLL_MAX_ATTEMPTS = 80;

export function ConfidenceLine({ initial }: { initial: RagConfidence | null | undefined }) {
  const [confidence, setConfidence] = useState<RagConfidence | null>(initial ?? null);

  useEffect(() => {
    setConfidence(initial ?? null);
  }, [initial]);

  useEffect(() => {
    if (!confidence || confidence.status !== "pending" || !confidence.job_id) return;
    const jobId = confidence.job_id;
    let cancelled = false;
    let attempts = 0;
    let timer = 0;
    const controller = new AbortController();

    const settle = (next: RagConfidence) => {
      if (!cancelled) setConfidence(next);
    };

    const tick = async () => {
      attempts += 1;
      try {
        const job = await getConfidence(jobId, controller.signal);
        if (cancelled) return;
        if (job.status === "done") {
          settle(job.confidence ?? { status: "error", score: null });
          return;
        }
        if (job.status === "error") {
          settle({ status: "error", score: null });
          return;
        }
      } catch {
        if (cancelled) return;
        if (attempts >= POLL_MAX_ATTEMPTS) {
          settle({ status: "error", score: null });
          return;
        }
      }
      if (attempts < POLL_MAX_ATTEMPTS) timer = window.setTimeout(tick, POLL_INTERVAL_MS);
    };

    timer = window.setTimeout(tick, POLL_FIRST_DELAY_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [confidence]);

  if (!confidence) return null;

  if (confidence.status === "pending" && confidence.job_id) {
    return (
      <p className="confidence" data-job={confidence.job_id}>
        <strong>Confidence</strong>
        <span className="confidence__pending">
          <span className="confidence__dot" aria-hidden="true" />
          computing…
        </span>
      </p>
    );
  }

  if (confidence.status === "error") {
    return (
      <p className="confidence">
        <strong>Confidence</strong>
        <span>unavailable</span>
      </p>
    );
  }

  if (confidence.score === null || confidence.score === undefined) return null;
  if (!Number.isFinite(Number(confidence.score))) return null;

  const componentNames: Record<string, string> = {
    citation_validity: "citations",
    supported_sentences: "grounding",
    numeric_accuracy: "numbers",
    retrieval_strength: "retrieval match",
  };
  const components = confidence.components
    ? Object.entries(confidence.components)
        .map(([key, value]) => {
          const label = componentNames[key] ?? key.replaceAll("_", " ");
          return `${label} ${Math.round(Number(value) * 100)}%`;
        })
        .join(" · ")
    : "";

  return (
    <p className="confidence">
      <strong>Confidence {Math.round(Number(confidence.score) * 100)}%</strong>
      <span>
        (automated check{components ? ` · ${components}` : ""})
      </span>
    </p>
  );
}

/* ---------- Grounded answer ---------- */

export function AnswerBox({ payload }: { payload: RagResponse }) {
  const ref = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      if (!ref.current) return;
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        gsap.from(".answer-box, .notice-box", {
          y: 18,
          scale: 0.99,
          autoAlpha: 0,
          duration: 0.55,
          ease: "power3.out",
          clearProps: "opacity,visibility,transform",
        });
      });
      return () => media.revert();
    },
    { scope: ref },
  );

  if (payload.status === "refused") {
    return (
      <div className="notice-box ticks" role="status" ref={ref}>
        <strong>Cannot answer this question</strong>
        {payload.message}
      </div>
    );
  }

  if (payload.status === "retrieval_only") {
    return (
      <div className="notice-box ticks" role="status" ref={ref}>
        <strong>Similar cases only</strong>
        {payload.message}
      </div>
    );
  }

  if (!payload.answer) return null;

  return (
    <div className="answer-box ticks" ref={ref}>
      <p className="answer-box__lead">Grounded answer</p>
      <div className="answer-box__text">
        <CitedText text={payload.answer} />
      </div>
      <ConfidenceLine initial={payload.confidence} />
      <p className="answer-note">
        Generated from the retrieved evidence and verified before display.
      </p>
    </div>
  );
}

/* ---------- Streaming answer ---------- */

export interface StreamView {
  sections: RagSection[];
  answer: string;
  note: string;
}

export const STREAM_INITIAL_NOTE =
  "Generating from the retrieved evidence; every sentence is verified before display.";

export function StreamingAnswer({ stream }: { stream: StreamView }) {
  return (
    <div className="answer-box ticks" aria-busy="true">
      <p className="answer-box__lead">Grounded answer</p>
      <div className="answer-box__text">
        <CitedText text={stream.answer} />
        <span className="stream-caret" aria-hidden="true">
          ▍
        </span>
      </div>
      <p className="answer-note">{stream.note}</p>
    </div>
  );
}

/* ---------- Evidence sections: label counts, base rates and cited cases ---------- */

function StatsTable({ section }: { section: RagSection }) {
  const stats: SectionStats = section.stats ?? {
    section: section.section,
    n_cases: section.n_cases,
    labels: [],
  };
  const rows = stats.labels ?? [];
  const caption =
    section.section === "image"
      ? `Computed over ${stats.n_cases} visually similar cases; base rate across all studies.`
      : `Computed over ${stats.n_cases} report-matched cases; counts reflect your description, not prevalence.`;

  if (!rows.length) {
    return <p className="hint">{caption} No tracked labels appear in this section.</p>;
  }

  return (
    <div className="table-scroll">
      <table className="stat-table">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Label</th>
            <th scope="col" className="num">
              Retrieved
            </th>
            <th scope="col" className="num">
              Retrieved %
            </th>
            <th scope="col" className="num">
              Corpus base rate
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <td>{prettyLabel(row.label)}</td>
              <td className="num">
                {row.count} / {stats.n_cases}
              </td>
              <td className="num">
                {fmtPct(row.fraction)}
                <span className="stat-bar" aria-hidden="true">
                  <span
                    className="stat-bar__fill"
                    style={{ transform: `scaleX(${clamp01(row.fraction)})` }}
                  />
                </span>
              </td>
              <td className="num">
                {fmtPct(row.base_rate)}
                <span className="stat-bar stat-bar--base" aria-hidden="true">
                  <span
                    className="stat-bar__fill"
                    style={{ transform: `scaleX(${clamp01(row.base_rate)})` }}
                  />
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RagCaseCard({ result, index }: { result: RagSection["cases"][number]; index: number }) {
  const rerank = result.rerank_score;
  const hasRerank = rerank !== null && rerank !== undefined && Number.isFinite(Number(rerank));
  return (
    <article className="case-card ticks" id={`rag-case-${result.study_id}`}>
      <div className="case-card__media">
        {result.images && result.images.length ? (
          <Thumbs images={result.images} />
        ) : (
          <div className="thumb-empty">no image</div>
        )}
      </div>
      <div className="case-card__top">
        <span className="case-card__rank">#{index + 1}</span>
        <span className="case-card__sid">{result.study_id}</span>
        <span
          className="case-card__score"
          title="Similarity score between 0 and 1; not a probability."
        >
          similarity <span className="num">{fmtScore(result.score)}</span>
        </span>
      </div>
      <p className="case-card__note">
        Similarity score, not a probability.
        {hasRerank ? ` · refined ${fmtScore(rerank)}` : ""}
      </p>
      <div className="case-card__body">
        <Chips labels={result.labels} />
        <ReportBlock findings={result.findings} impression={result.impression} />
      </div>
    </article>
  );
}

function EvidenceSection({ section }: { section: RagSection }) {
  return (
    <section className="evidence-section ticks" aria-label={`${section.section} retrieved section`}>
      <div className="frame__head">
        <h4 className="frame__title">{section.title}</h4>
        <span className="pill">
          {section.section === "image" ? "Image-matched" : "Report-matched"}
        </span>
      </div>
      <p className="evidence-section__note">
        {section.section === "image"
          ? "Counts here are evidence about visually similar past cases."
          : "These cases were matched by report text. Counts reflect your description, not prevalence, and are not used to claim how common a finding is."}
      </p>
      <StatsTable section={section} />
      <div className="cases-grid">
        {section.cases.map((result, index) => (
          <RagCaseCard key={`${result.study_id}-${index}`} result={result} index={index} />
        ))}
      </div>
    </section>
  );
}

export function RagEvidence({ sections }: { sections: RagSection[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const key = sections.map((section) => `${section.section}:${section.cases.length}`).join("|");

  useGSAP(
    () => {
      if (!ref.current) return;
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        const timeline = gsap.timeline({ defaults: { ease: "power3.out" } });
        timeline
          .from(".evidence__title", { y: 14, autoAlpha: 0, duration: 0.45 })
          .from(
            ".evidence-section",
            {
              y: 22,
              autoAlpha: 0,
              duration: 0.6,
              stagger: 0.09,
              clearProps: "opacity,visibility,transform",
            },
            "-=0.25",
          )
          .from(
            ".evidence-section .stat-table tbody tr",
            {
              y: 8,
              autoAlpha: 0,
              duration: 0.4,
              stagger: 0.03,
              ease: "power2.out",
            },
            "-=0.35",
          );
      });
      return () => media.revert();
    },
    { scope: ref, dependencies: [key], revertOnUpdate: true },
  );

  if (!sections || sections.length === 0) return null;

  return (
    <div className="evidence" ref={ref}>
      <h3 className="evidence__title">Retrieved evidence</h3>
      <div className="evidence__list">
        {sections.map((section, index) => (
          <EvidenceSection key={`${section.section}-${index}`} section={section} />
        ))}
      </div>
    </div>
  );
}

export function AskResult({ payload }: { payload: RagResponse }) {
  const hasAnswerBlock = payload.status !== "answered" || Boolean(payload.answer);
  const hasSections = Array.isArray(payload.sections) && payload.sections.length > 0;
  return (
    <div className="ask-results">
      {hasAnswerBlock ? <AnswerBox payload={payload} /> : null}
      {!hasAnswerBlock && !hasSections ? (
        <p className="empty-note">No evidence returned.</p>
      ) : null}
      <RagEvidence sections={payload.sections ?? []} />
    </div>
  );
}

export function providerStreamNote(): string {
  return "Generating from the retrieved evidence; verifying each sentence before display.";
}
