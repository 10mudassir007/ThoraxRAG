import { useEffect } from "react";
import { gsap } from "../lib/motion";

/**
 * Subtle magnetic pull on `.btn` elements (fine pointers, motion permitted).
 * Uses a delegated listener so buttons mounted later (tab panels) are covered.
 */
export function useMagneticButtons() {
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (!window.matchMedia("(pointer: fine)").matches) return;

    let active: HTMLElement | null = null;
    let moveX: ((value: number) => void) | null = null;
    let moveY: ((value: number) => void) | null = null;
    const tweens: gsap.core.Tween[] = [];

    const release = (elastic: boolean) => {
      if (!active) return;
      const element = active;
      active = null;
      moveX = null;
      moveY = null;
      tweens.push(
        gsap.to(element, {
          x: 0,
          y: 0,
          duration: elastic ? 0.55 : 0.32,
          ease: elastic ? "elastic.out(1, 0.55)" : "power3.out",
          overwrite: "auto",
        }),
      );
    };

    const onMove = (event: PointerEvent) => {
      const target = (event.target as Element | null)?.closest?.(".btn") as HTMLElement | null;
      const usable =
        target && !target.hasAttribute("disabled") && target.getAttribute("aria-disabled") !== "true"
          ? target
          : null;

      if (usable !== active) {
        if (active) {
          tweens.push(
            gsap.to(active, {
              x: 0,
              y: 0,
              duration: 0.32,
              ease: "power3.out",
              overwrite: "auto",
            }),
          );
        }
        active = usable;
        if (active) {
          moveX = gsap.quickTo(active, "x", { duration: 0.35, ease: "power3.out" });
          moveY = gsap.quickTo(active, "y", { duration: 0.35, ease: "power3.out" });
        }
      }

      if (!active || !moveX || !moveY) return;
      const rect = active.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const relX = (event.clientX - (rect.left + rect.width / 2)) / (rect.width / 2);
      const relY = (event.clientY - (rect.top + rect.height / 2)) / (rect.height / 2);
      moveX(gsap.utils.clamp(-1, 1, relX) * 5.5);
      moveY(gsap.utils.clamp(-1, 1, relY) * 3.8);
    };

    const onLeave = () => release(true);
    const onBlur = () => release(false);

    document.addEventListener("pointermove", onMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onLeave);
    window.addEventListener("blur", onBlur);

    return () => {
      document.removeEventListener("pointermove", onMove);
      document.documentElement.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("blur", onBlur);
      tweens.forEach((tween) => tween.kill());
      if (active) gsap.set(active, { clearProps: "transform" });
    };
  }, []);
}
