import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronLeft, ChevronRight, TriangleAlert, X } from "lucide-react";
import type { StudyImage } from "../lib/types";
import { prettyLabel } from "../lib/format";

/* ---------- Chips: shared labels carry the lime signal ---------- */

export function Chips({
  labels,
  sharedLabels = [],
}: {
  labels: string[] | null | undefined;
  sharedLabels?: string[];
}) {
  if (!Array.isArray(labels) || labels.length === 0) {
    return (
      <div className="chips">
        <span className="chip chip--none">no labels</span>
      </div>
    );
  }

  const shared = new Set(Array.isArray(sharedLabels) ? sharedLabels : []);
  return (
    <div className="chips">
      {labels.map((label, index) => {
        const isShared = shared.has(label);
        const title = isShared
          ? `${label} — shared with the query study`
          : label;
        return (
          <span
            key={`${label}-${index}`}
            className={`chip${isShared ? " chip--shared" : ""}`}
            title={title}
          >
            {isShared ? (
              <Check className="chip__icon" size={13} strokeWidth={2} aria-hidden="true" />
            ) : null}
            {prettyLabel(label)}
          </span>
        );
      })}
    </div>
  );
}

/* ---------- Report text: data from the retrieved case, never markup ---------- */

export function ReportBlock({
  findings,
  impression,
}: {
  findings: string;
  impression: string;
}) {
  return (
    <dl className="report">
      <dt className="report__term">Findings</dt>
      <dd className="report__desc">
        {findings ? findings : <span className="u-muted">(empty)</span>}
      </dd>
      <dt className="report__term">Impression</dt>
      <dd className="report__desc">
        {impression ? impression : <span className="u-muted">(empty)</span>}
      </dd>
    </dl>
  );
}

/* ---------- In-app radiograph viewer (no new tabs) ---------- */

function ImageViewer({
  images,
  index,
  onClose,
  onNavigate,
}: {
  images: StudyImage[];
  index: number;
  onClose: () => void;
  onNavigate: (delta: number) => void;
}) {
  const image = images[index];
  const multiple = images.length > 1;
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const viewLabel = prettyLabel(image.view) || "Chest radiograph";

  useEffect(() => {
    const body = document.body;
    const prevOverflow = body.style.overflow;
    const prevPaddingRight = body.style.paddingRight;
    const scrollbarGap = window.innerWidth - document.documentElement.clientWidth;
    const previouslyFocused =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    body.style.overflow = "hidden";
    if (scrollbarGap > 0) body.style.paddingRight = `${scrollbarGap}px`;
    closeRef.current?.focus();

    return () => {
      body.style.overflow = prevOverflow;
      body.style.paddingRight = prevPaddingRight;
      previouslyFocused?.focus();
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      } else if (multiple && event.key === "ArrowLeft") {
        event.preventDefault();
        onNavigate(-1);
      } else if (multiple && event.key === "ArrowRight") {
        event.preventDefault();
        onNavigate(1);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [multiple, onClose, onNavigate]);

  const trapFocus = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "Tab") return;
    const focusable = dialogRef.current?.querySelectorAll<HTMLElement>(
      'button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])',
    );
    if (!focusable || focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return createPortal(
    <div
      className="img-viewer"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="img-viewer__dialog ticks"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={dialogRef}
        onKeyDown={trapFocus}
      >
        <header className="img-viewer__head">
          <div className="img-viewer__titles">
            <p className="img-viewer__eyebrow">
              Radiograph
              {multiple ? ` · ${index + 1} of ${images.length}` : ""}
            </p>
            <h2 className="img-viewer__title" id={titleId}>
              {viewLabel}
            </h2>
          </div>
          <button
            ref={closeRef}
            type="button"
            className="img-viewer__close"
            onClick={onClose}
            aria-label="Close image viewer"
          >
            <X size={18} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </header>

        <div className="img-viewer__stage">
          {multiple ? (
            <button
              type="button"
              className="img-viewer__nav img-viewer__nav--prev"
              onClick={() => onNavigate(-1)}
              aria-label="Previous image"
            >
              <ChevronLeft size={22} strokeWidth={1.75} aria-hidden="true" />
            </button>
          ) : null}

          <figure className="img-viewer__figure">
            <img
              key={image.image_id}
              className="img-viewer__img"
              src={image.url}
              alt={`${viewLabel} image from the retrieved case`}
            />
          </figure>

          {multiple ? (
            <button
              type="button"
              className="img-viewer__nav img-viewer__nav--next"
              onClick={() => onNavigate(1)}
              aria-label="Next image"
            >
              <ChevronRight size={22} strokeWidth={1.75} aria-hidden="true" />
            </button>
          ) : null}
        </div>

        <footer className="img-viewer__foot">
          <span className="img-viewer__id">{image.image_id}</span>
          {image.view ? (
            <span className="img-viewer__view">{prettyLabel(image.view)}</span>
          ) : null}
          <span className="img-viewer__hint">
            Esc to close{multiple ? " · ← → to browse" : ""}
          </span>
        </footer>
      </div>
    </div>,
    document.body,
  );
}

/* ---------- Radiograph thumbnails (real IU X-Ray images from /api/images) ---------- */

export function Thumbs({ images }: { images: StudyImage[] }) {
  const [active, setActive] = useState<number | null>(null);
  const count = images.length;

  const closeViewer = useCallback(() => setActive(null), []);
  const stepViewer = useCallback(
    (delta: number) => {
      setActive((current) => {
        if (current === null || count === 0) return current;
        return (Math.min(current, count - 1) + delta + count) % count;
      });
    },
    [count],
  );

  useEffect(() => {
    if (active === null) return;
    if (count === 0) setActive(null);
    else if (active >= count) setActive(count - 1);
  }, [active, count]);

  if (!count) return null;

  const single = count === 1;
  const safeActive =
    active === null || count === 0
      ? null
      : Math.min(Math.max(active, 0), count - 1);

  return (
    <>
      <div className={`thumbs${single ? " thumbs--single" : ""}`}>
        {images.map((image, index) => (
          <button
            key={image.image_id}
            type="button"
            className={`thumb${single ? " thumb--single" : ""}`}
            onClick={() => setActive(index)}
            aria-haspopup="dialog"
            title={`View ${prettyLabel(image.view) || "radiograph"} image`}
          >
            <img
              src={image.url}
              alt={`${prettyLabel(image.view) || "Chest radiograph"} image from the retrieved case`}
              loading="lazy"
            />
            {image.view ? <span className="thumb__view">{image.view}</span> : null}
          </button>
        ))}
      </div>
      {safeActive !== null ? (
        <ImageViewer
          images={images}
          index={safeActive}
          onClose={closeViewer}
          onNavigate={stepViewer}
        />
      ) : null}
    </>
  );
}

/* ---------- Status note ---------- */

export function StatusNote({
  message,
  kind,
}: {
  message: string;
  kind: "busy" | "error";
}) {
  return (
    <div
      className={`status-note${kind === "error" ? " status-note--error" : ""}`}
      role="status"
      aria-live="polite"
    >
      {kind === "error" ? (
        <TriangleAlert className="status-note__icon" size={16} strokeWidth={1.75} aria-hidden="true" />
      ) : (
        <span className="spinner" aria-hidden="true" />
      )}
      <span>{message}</span>
    </div>
  );
}
