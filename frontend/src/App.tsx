import { useEffect, useState } from "react";
import type { Mode, StatusResponse, StudyListItem } from "./lib/types";
import {
  errorMessage,
  getStatus,
  getStudies,
  isDemoMode,
  subscribeDemoMode,
} from "./lib/api";
import { AmbientField } from "./components/AmbientField";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { ScrollProgress } from "./components/ScrollProgress";
import { SiteHeader } from "./components/SiteHeader";
import { Workbench } from "./components/Workbench";
import { useMagneticButtons } from "./hooks/useMagneticButtons";

type BootState = "loading" | "ready" | "error";

export default function App() {
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [studies, setStudies] = useState<StudyListItem[]>([]);
  const [bootState, setBootState] = useState<BootState>("loading");
  const [bootError, setBootError] = useState<string | null>(null);
  const [demo, setDemo] = useState(isDemoMode());
  const [mode, setMode] = useState<Mode>("study");

  useMagneticButtons();

  useEffect(() => subscribeDemoMode(setDemo), []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    (async () => {
      try {
        const [statusResponse, studiesResponse] = await Promise.all([
          getStatus(controller.signal),
          getStudies(controller.signal),
        ]);
        if (!active) return;
        setStatus(statusResponse);
        setStudies(studiesResponse.studies ?? []);
        setBootState("ready");
      } catch (error) {
        if (!active) return;
        setBootError(errorMessage(error));
        setBootState("error");
      }
    })();

    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  return (
    <div className="page" id="top">
      <ScrollProgress />
      <AmbientField />

      <a className="skip-link" href="#workbench">
        Skip to workbench
      </a>

      <SiteHeader state={bootState} demo={demo} />

      {demo ? (
        <div className="demo-banner" role="status">
          <span className="demo-banner__dot" aria-hidden="true" />
          API unavailable — showing bundled static demo data. Retrieval and answers are not
          live.
        </div>
      ) : null}

      <main className="page__main" id="main">
        <Hero onChooseMode={setMode} />
        <Workbench
          studies={studies}
          studiesLoaded={bootState === "ready"}
          bootError={bootError}
          mode={mode}
          onModeChange={setMode}
        />
      </main>

      <Footer status={status} state={bootState} />
    </div>
  );
}
