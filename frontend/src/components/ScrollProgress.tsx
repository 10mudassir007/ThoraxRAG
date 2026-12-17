import { useRef } from "react";
import { gsap, MOTION_OK, ScrollTrigger, useGSAP } from "../lib/motion";

/** GSAP ScrollTrigger hairline that tracks read progress across the page. */
export function ScrollProgress() {
  const barRef = useRef<HTMLDivElement>(null);

  useGSAP(() => {
    const bar = barRef.current;
    if (!bar) return;

    const media = gsap.matchMedia();

    media.add(MOTION_OK, () => {
      gsap.set(bar, { scaleX: 0 });
      const tween = gsap.to(bar, {
        scaleX: 1,
        ease: "none",
        scrollTrigger: {
          trigger: document.body,
          start: "top top",
          end: "bottom bottom",
          scrub: 0.25,
        },
      });
      return () => {
        tween.kill();
        gsap.set(bar, { scaleX: 1 });
      };
    });

    media.add("(prefers-reduced-motion: reduce)", () => {
      gsap.set(bar, { scaleX: 0 });
      const trigger = ScrollTrigger.create({
        trigger: document.body,
        start: "top top",
        end: "bottom bottom",
        onUpdate: (self) => gsap.set(bar, { scaleX: self.progress }),
        onRefresh: (self) => gsap.set(bar, { scaleX: self.progress }),
      });
      return () => trigger.kill();
    });

    return () => media.revert();
  }, []);

  return (
    <div className="scroll-progress" aria-hidden="true">
      <div ref={barRef} className="scroll-progress__bar" />
    </div>
  );
}
