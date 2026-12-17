import { useRef } from "react";
import { ArrowDown, ArrowRight } from "lucide-react";
import type { Mode } from "../lib/types";
import { gsap, MOTION_OK, useGSAP } from "../lib/motion";
import { ProjectionField } from "./ProjectionField";

export function Hero({ onChooseMode }: { onChooseMode: (mode: Mode) => void }) {
  const heroRef = useRef<HTMLElement>(null);

  useGSAP(
    () => {
      const media = gsap.matchMedia();

      media.add(MOTION_OK, () => {
        const timeline = gsap.timeline({ defaults: { ease: "power4.out" } });
        timeline
          .from(".hero__line-inner", {
            yPercent: 118,
            rotate: 2.5,
            duration: 1.05,
            stagger: 0.1,
          })
          .from(
            ".hero__lede",
            { y: 20, autoAlpha: 0, duration: 0.8, ease: "power3.out" },
            "-=0.55",
          )
          .from(
            ".hero__actions > *",
            { y: 14, autoAlpha: 0, duration: 0.6, stagger: 0.08, ease: "power3.out" },
            "-=0.5",
          )
          .from(
            ".hero__stage",
            { y: 26, scale: 0.96, autoAlpha: 0, duration: 1.15, ease: "power3.out" },
            "-=0.95",
          )
          .from(
            ".stage__status",
            { autoAlpha: 0, x: -10, duration: 0.5, ease: "power2.out" },
            "-=0.65",
          )
          .from(
            ".stage__callout",
            { autoAlpha: 0, y: 10, duration: 0.6, stagger: 0.12, ease: "power2.out" },
            "-=0.4",
          );

        /* Scroll-scrubbed parallax: the copy drifts up while the field settles down. */
        const scrub = {
          trigger: heroRef.current ?? ".hero",
          start: "top top",
          end: "bottom top",
          scrub: 0.6,
        };
        gsap.to(".hero__copy", { yPercent: -7, autoAlpha: 0.22, ease: "none", scrollTrigger: scrub });
        gsap.to(".hero__stage", { yPercent: 11, ease: "none", scrollTrigger: scrub });

        return () => {
          timeline.kill();
        };
      });

      return () => media.revert();
    },
    { scope: heroRef },
  );

  return (
    <section className="hero container" aria-labelledby="hero-title" ref={heroRef}>
      <div className="hero__grid">
        <div className="hero__copy">
          <h1 className="hero__title" id="hero-title">
            <span className="hero__line">
              <span className="hero__line-inner">Similar cases,</span>
            </span>{" "}
            <span className="hero__line">
              <span className="hero__line-inner">cited evidence.</span>
            </span>
          </h1>
          <p className="hero__lede">
            ThoraxRAG retrieves visually and textually similar IU X-Ray studies, then
            answers questions only from their reports and computed label counts. Every
            sentence is verified against the retrieved evidence before it is shown.
          </p>
          <div className="hero__actions">
            <a className="btn" href="#workbench">
              Open the workbench
              <ArrowDown className="btn__icon" size={17} strokeWidth={1.75} aria-hidden="true" />
            </a>
            <a
              className="btn btn--line"
              href="#workbench"
              onClick={() => onChooseMode("ask")}
            >
              Ask a question
              <ArrowRight className="btn__icon" size={17} strokeWidth={1.75} aria-hidden="true" />
            </a>
          </div>
        </div>

        <div className="hero__stage">
          <div
            className="stage ticks"
            role="img"
            aria-label="A slowly turning point cloud of similar chest X-ray cases. A sweep passes through the points and highlighted lime points mark cases returned by a search."
          >
            <ProjectionField />
            <div className="stage__fade" aria-hidden="true" />
            <div className="stage__status" aria-hidden="true">
              <span className="pill__dot u-accent" />
              Case similarity map
            </div>
            <div className="stage__callout stage__callout--a" aria-hidden="true">
              <div className="callout__text">
                <span className="callout__figure">Similar cases</span>
                <span className="callout__unit">grouped by resemblance</span>
              </div>
              <span className="callout__leader" />
            </div>
            <div className="stage__callout stage__callout--b" aria-hidden="true">
              <span className="callout__leader" />
              <div className="callout__text">
                <span className="callout__figure">Highlighted</span>
                <span className="callout__unit">cases returned by a search</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
