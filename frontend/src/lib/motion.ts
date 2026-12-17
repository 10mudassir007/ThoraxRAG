/** GSAP setup shared by the hero timeline, scroll reveals and card staggers. */

import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(useGSAP, ScrollTrigger);

/* Keep reveals synced to real time even on very slow frames or after a tab switch. */
gsap.ticker.lagSmoothing(0);

/** Only animate when the visitor has not asked for reduced motion. */
export const MOTION_OK = "(prefers-reduced-motion: no-preference)";

export { gsap, ScrollTrigger, useGSAP };
