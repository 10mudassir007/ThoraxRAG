import { useRef } from "react";
import type { SearchResponse, SearchResultCard } from "../lib/types";
import { fmtScore } from "../lib/format";
import { gsap, MOTION_OK, useGSAP } from "../lib/motion";
import { Chips, ReportBlock, Thumbs } from "./ui";

function ResultCard({ result, index }: { result: SearchResultCard; index: number }) {
  return (
    <article className="case-card ticks">
      <div className="case-card__media">
        {result.images && result.images.length ? (
          <Thumbs images={result.images} />
        ) : (
          <div className="thumb-empty">no image</div>
        )}
      </div>
      <div className="case-card__top">
        <span className="case-card__rank">Rank {index + 1}</span>
        <span className="case-card__sid">{result.study_id}</span>
        <span
          className="case-card__score"
          title="Similarity score between 0 and 1; not a probability."
        >
          similarity <span className="num">{fmtScore(result.score)}</span>
        </span>
      </div>
      <p className="case-card__note">Similarity score, not a probability.</p>
      <div className="case-card__body">
        <Chips labels={result.labels} sharedLabels={result.shared_labels} />
        <ReportBlock findings={result.findings} impression={result.impression} />
      </div>
    </article>
  );
}

export function SearchResults({ payload }: { payload: SearchResponse }) {
  const results = payload.results ?? [];
  const heading =
    payload.mode === "study"
      ? `Top ${results.length} similar cases for ${payload.query.study_id}`
      : `Top ${results.length} similar cases for the upload`;

  const gridRef = useRef<HTMLDivElement>(null);
  const key = `${payload.mode}:${results.map((result) => result.study_id).join(",")}`;

  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        const timeline = gsap.timeline({ defaults: { ease: "power3.out" } });
        timeline
          .from(".results-block__head", { y: 14, autoAlpha: 0, duration: 0.45 })
          .from(
            ".case-card",
            {
              y: 20,
              scale: 0.985,
              autoAlpha: 0,
              duration: 0.58,
              stagger: 0.055,
              clearProps: "opacity,visibility,transform",
            },
            "-=0.3",
          );
      });
      return () => media.revert();
    },
    { scope: gridRef, dependencies: [key], revertOnUpdate: true },
  );

  return (
    <section className="results-block" aria-label="Similar cases" ref={gridRef}>
      <div className="results-block__head">
        <h3 className="results-block__title">{heading}</h3>
        {payload.mode === "study" ? (
          <p className="legend">
            <span className="chip chip--shared">
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M20 6 9 17l-5-5" />
              </svg>
              label
            </span>
            shared with the query study&apos;s dataset labels
          </p>
        ) : null}
      </div>
      {results.length ? (
        <div className="cases-grid">
          {results.map((result, index) => (
            <ResultCard key={`${result.study_id}-${index}`} result={result} index={index} />
          ))}
        </div>
      ) : (
        <p className="empty-note">No results.</p>
      )}
    </section>
  );
}
