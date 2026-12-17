import { useEffect, useState } from "react";

/** Sixteen steel dots on two rings and one lime centre: the 17 label axes. */
export function BrandMark() {
  const inner = Array.from({ length: 6 }, (_, i) => {
    const angle = (i / 6) * Math.PI * 2 - Math.PI / 2;
    return { x: 18 + Math.cos(angle) * 7.2, y: 18 + Math.sin(angle) * 7.2, r: 1.55 };
  });
  const outer = Array.from({ length: 10 }, (_, i) => {
    const angle = (i / 10) * Math.PI * 2 - Math.PI / 2 + 0.3;
    return {
      x: 18 + Math.cos(angle) * 13.2,
      y: 18 + Math.sin(angle) * 13.2,
      r: i % 3 === 0 ? 1.35 : 1.05,
    };
  });

  return (
    <svg
      className="brand__mark"
      width="34"
      height="34"
      viewBox="0 0 36 36"
      fill="none"
      aria-hidden="true"
    >
      <circle cx="18" cy="18" r="3" fill="var(--color-accent)" />
      {inner.map((dot, i) => (
        <circle key={`i-${i}`} cx={dot.x} cy={dot.y} r={dot.r} fill="currentColor" />
      ))}
      {outer.map((dot, i) => (
        <circle
          key={`o-${i}`}
          cx={dot.x}
          cy={dot.y}
          r={dot.r}
          fill="currentColor"
          opacity={0.55 + (i % 3) * 0.18}
        />
      ))}
    </svg>
  );
}

export function SiteHeader({
  state,
  demo,
}: {
  state: "loading" | "ready" | "error";
  demo: boolean;
}) {
  const [stuck, setStuck] = useState(false);

  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      setStuck(window.scrollY > 12);
    };
    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <header className={`site-header${stuck ? " is-stuck" : ""}`}>
      <div className="site-header__inner container">
        <a className="brand" href="#top" aria-label="ThoraxRAG — back to top">
          <BrandMark />
          <span>
            <span className="brand__name">ThoraxRAG</span>
            <span className="brand__sub">Similar-case retrieval over IU X-Ray</span>
          </span>
        </a>
        <div className="header-meta">
          <span className="pill">For clinical use only</span>
          {demo ? (
            <span className="pill pill--demo" title="The API is unavailable; bundled static demo data is shown.">
              <span className="pill__dot" aria-hidden="true" />
              Demo
            </span>
          ) : state === "ready" ? (
            <span className="pill pill--live">
              <span className="pill__dot" aria-hidden="true" />
              Live
            </span>
          ) : (
            <span className="pill">
              {state === "loading" ? "Connecting" : "Unavailable"}
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
