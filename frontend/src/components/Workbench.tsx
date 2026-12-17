import {
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent,
} from "react";
import {
  ArrowRight,
  ChevronDown,
  Database,
  Image as ImageIcon,
  MessageSquareText,
  Search,
} from "lucide-react";
import type {
  Mode,
  RagResponse,
  RagSection,
  SearchResponse,
  StudyInfo,
  StudyListItem,
} from "../lib/types";
import {
  ApiError,
  askQuestion,
  errorMessage,
  getStudy,
  searchImages,
  searchStudy,
  streamAsk,
} from "../lib/api";
import { clampK, prettyLabel } from "../lib/format";
import { gsap, MOTION_OK, useGSAP } from "../lib/motion";
import {
  AskResult,
  RagEvidence,
  STREAM_INITIAL_NOTE,
  StreamingAnswer,
  providerStreamNote,
  type StreamView,
} from "./AskAnswer";
import { SearchResults } from "./Cases";
import { DatasetQueryPanel, UploadQueryPanel, type UploadPreview } from "./QueryPanel";
import { StatusNote } from "./ui";
import { WorkbenchField } from "./WorkbenchField";

type BusyState = { message: string; kind: "busy" | "error" } | null;
type AskViewState =
  | { phase: "stream"; stream: StreamView }
  | { phase: "final"; payload: RagResponse }
  | null;
interface UploadSlot {
  file: File;
  url: string;
}

const ACCEPT = "image/png,image/jpeg,image/bmp,image/tiff";

const TAB_DEFS: { mode: Mode; label: string; hint: string; Icon: typeof Database }[] = [
  { mode: "study", label: "Dataset study", hint: "Pick from IU X-Ray", Icon: Database },
  { mode: "upload", label: "Upload images", hint: "Frontal or lateral", Icon: ImageIcon },
  { mode: "ask", label: "Ask a question", hint: "Cited answer", Icon: MessageSquareText },
];

const DESK_COPY: Record<Mode, { title: string; body: string }> = {
  study: {
    title: "Begin with a known study.",
    body: "Pick a case from IU X-Ray and compare it with its closest matches side by side.",
  },
  upload: {
    title: "Begin with a radiograph.",
    body: "Add a frontal or lateral view to find visually similar past cases.",
  },
  ask: {
    title: "Begin with a clinical question.",
    body: "Retrieve relevant cases, then read the cited answer beside the evidence.",
  },
};

function optionText(study: StudyListItem): string {
  const labels = study.labels
    .slice(0, 3)
    .map((label) => prettyLabel(label))
    .join(", ");
  return `${study.study_id} · ${study.n_images} img · ${labels || "no labels"}`;
}

export function Workbench({
  studies,
  studiesLoaded,
  bootError,
  mode,
  onModeChange,
}: {
  studies: StudyListItem[];
  studiesLoaded: boolean;
  bootError: string | null;
  mode: Mode;
  onModeChange: (mode: Mode) => void;
}) {
  const sectionRef = useRef<HTMLElement>(null);
  const tabRefs = useRef<Record<Mode, HTMLButtonElement | null>>({
    study: null,
    upload: null,
    ask: null,
  });
  const tabRuleRef = useRef<HTMLSpanElement | null>(null);

  const [status, setStatus] = useState<BusyState>(null);
  const [queryStudy, setQueryStudy] = useState<StudyInfo | null>(null);
  const [uploadPreview, setUploadPreview] = useState<UploadPreview[] | null>(null);
  const [searchPayload, setSearchPayload] = useState<SearchResponse | null>(null);
  const [askView, setAskView] = useState<AskViewState>(null);

  /* Dataset study mode */
  const [filter, setFilter] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [studyK, setStudyK] = useState("10");
  const [studyBusy, setStudyBusy] = useState(false);

  /* Upload mode */
  const [frontal, setFrontal] = useState<UploadSlot | null>(null);
  const [lateral, setLateral] = useState<UploadSlot | null>(null);
  const [uploadK, setUploadK] = useState("10");
  const [uploadBusy, setUploadBusy] = useState(false);

  /* Ask mode */
  const [question, setQuestion] = useState("");
  const [askStudy, setAskStudy] = useState("");
  const [askFrontal, setAskFrontal] = useState<File | null>(null);
  const [askLateral, setAskLateral] = useState<File | null>(null);
  const [streamEnabled, setStreamEnabled] = useState(true);
  const [askBusy, setAskBusy] = useState(false);

  const queryToken = useRef(0);
  const askToken = useRef(0);

  /* Object URLs are released when replaced, cleared or unmounted. */
  useLayoutEffect(
    () => () => {
      if (frontal) URL.revokeObjectURL(frontal.url);
    },
    [frontal],
  );
  useLayoutEffect(
    () => () => {
      if (lateral) URL.revokeObjectURL(lateral.url);
    },
    [lateral],
  );
  useLayoutEffect(
    () => () => {
      if (uploadPreview) uploadPreview.forEach((preview) => URL.revokeObjectURL(preview.url));
    },
    [uploadPreview],
  );

  /* Switching modes clears the previous mode's query, results and status. */
  useLayoutEffect(() => {
    queryToken.current += 1;
    askToken.current += 1;
    setStatus(null);
    setQueryStudy(null);
    setUploadPreview(null);
    setSearchPayload(null);
    setAskView(null);
    setStudyBusy(false);
    setUploadBusy(false);
    setAskBusy(false);
  }, [mode]);

  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        gsap.from(".section-head__copy > *", {
          y: 22,
          autoAlpha: 0,
          duration: 0.65,
          stagger: 0.1,
          ease: "power3.out",
          scrollTrigger: {
            trigger: ".section-head",
            start: "top 88%",
            once: true,
          },
        });
        const timeline = gsap.timeline({
          defaults: { ease: "power3.out" },
          scrollTrigger: {
            trigger: ".wb",
            start: "top 88%",
            once: true,
          },
        });
        timeline
          .from(".wb", { y: 28, autoAlpha: 0, duration: 0.75 })
          .from(
            ".wb__field",
            { autoAlpha: 0, scale: 0.94, duration: 0.85, ease: "power3.out" },
            "-=0.5",
          )
          .from(
            ".tabs .tab",
            { y: 10, autoAlpha: 0, duration: 0.45, stagger: 0.06 },
            "-=0.55",
          );
      });
      return () => media.revert();
    },
    { scope: sectionRef },
  );

  /* Physical desk feel: the field drifts slowly as the panel scrolls through view. */
  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        gsap.to(".wb__field", {
          yPercent: 6,
          ease: "none",
          scrollTrigger: {
            trigger: ".wb",
            start: "top 78%",
            end: "bottom 22%",
            scrub: 0.55,
          },
        });
      });
      return () => media.revert();
    },
    { scope: sectionRef },
  );

  /* Each mode swap refreshes the desk copy and settles the active form. */
  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add(MOTION_OK, () => {
        const timeline = gsap.timeline({ defaults: { ease: "power2.out" } });
        timeline
          .from(".wb__intro > *", {
            y: 12,
            autoAlpha: 0,
            duration: 0.42,
            stagger: 0.06,
            clearProps: "opacity,visibility,transform",
          })
          .from(
            ".mode-form > *",
            {
              y: 12,
              autoAlpha: 0,
              duration: 0.45,
              stagger: 0.045,
              clearProps: "opacity,visibility,transform",
            },
            "-=0.22",
          );
      });
      return () => media.revert();
    },
    { scope: sectionRef, dependencies: [mode], revertOnUpdate: true },
  );

  /* Slide the active-tab underline to the current tab; instant under reduced motion. */
  useLayoutEffect(() => {
    const tabs = sectionRef.current?.querySelector<HTMLElement>(".tabs");
    const active = tabRefs.current[mode];
    const rule = tabRuleRef.current;
    if (!tabs || !active || !rule) return;
    const tabsRect = tabs.getBoundingClientRect();
    const tabRect = active.getBoundingClientRect();
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    gsap.to(rule, {
      x: tabRect.left - tabsRect.left,
      width: tabRect.width,
      duration: reduced ? 0 : 0.5,
      ease: "power3.out",
      overwrite: "auto",
    });
  }, [mode]);

  const { matches, truncated } = useMemo(() => {
    const query = filter.trim().toUpperCase();
    const found: StudyListItem[] = [];
    let cut = false;
    for (const study of studies) {
      const id = study.study_id.toUpperCase();
      if (query && !id.startsWith(query) && !id.includes(query)) continue;
      if (found.length >= 500) {
        cut = true;
        break;
      }
      found.push(study);
    }
    return { matches: found, truncated: cut };
  }, [filter, studies]);

  const effectiveSelectedId = useMemo(() => {
    if (matches.some((study) => study.study_id === selectedId)) return selectedId;
    return matches[0]?.study_id ?? "";
  }, [matches, selectedId]);

  const studyHint = useMemo(() => {
    if (!studiesLoaded) return bootError ? "Study list unavailable." : "Loading studies…";
    if (matches.length === 0) return "No studies match that filter.";
    if (truncated) return "Showing the first 500 matches — type above to narrow the list.";
    return `${matches.length} matching studies.`;
  }, [bootError, matches.length, studiesLoaded, truncated]);

  const examples = useMemo(
    () => studies.filter((study) => study.n_images >= 2).slice(0, 3),
    [studies],
  );

  const datalistStudies = useMemo(() => studies.slice(0, 500), [studies]);

  const loadStudy = useCallback(async (studyId: string) => {
    const token = ++queryToken.current;
    setStatus({ message: "Loading query study…", kind: "busy" });
    try {
      const payload = await getStudy(studyId);
      if (token !== queryToken.current) return;
      setQueryStudy(payload.query);
      setUploadPreview(null);
      setSearchPayload(null);
      setStatus(null);
    } catch (error) {
      if (token !== queryToken.current) return;
      setStatus({ message: errorMessage(error), kind: "error" });
    }
  }, []);

  const runStudySearch = async () => {
    if (studyBusy) return;
    const studyId = effectiveSelectedId;
    if (!studyId) {
      setStatus({ message: "Pick a dataset study first.", kind: "error" });
      return;
    }
    const k = clampK(studyK);
    setStudyK(String(k));
    const token = ++queryToken.current;
    setStudyBusy(true);
    setStatus({ message: `Searching for cases similar to ${studyId}…`, kind: "busy" });
    try {
      const payload = await searchStudy(studyId, k);
      if (token !== queryToken.current) return;
      if (payload.mode === "study") setQueryStudy(payload.query);
      setUploadPreview(null);
      setSearchPayload(payload);
      setStatus(null);
    } catch (error) {
      if (token !== queryToken.current) return;
      setStatus({ message: errorMessage(error), kind: "error" });
    } finally {
      if (token === queryToken.current) setStudyBusy(false);
    }
  };

  const runUploadSearch = async () => {
    if (uploadBusy) return;
    const slots = [frontal, lateral].filter((slot): slot is UploadSlot => slot !== null);
    if (slots.length === 0) {
      setStatus({ message: "Choose a frontal and/or lateral image first.", kind: "error" });
      return;
    }
    const k = clampK(uploadK);
    setUploadK(String(k));
    const token = ++queryToken.current;
    setUploadBusy(true);
    setStatus({ message: "Searching for similar cases…", kind: "busy" });
    try {
      const payload = await searchImages(
        slots.map((slot) => slot.file),
        k,
      );
      if (token !== queryToken.current) return;
      setQueryStudy(null);
      setUploadPreview(
        slots.map((slot) => ({
          url: URL.createObjectURL(slot.file),
          name: slot.file.name,
        })),
      );
      setSearchPayload(payload);
      setStatus(null);
    } catch (error) {
      if (token !== queryToken.current) return;
      setStatus({ message: errorMessage(error), kind: "error" });
    } finally {
      if (token === queryToken.current) setUploadBusy(false);
    }
  };

  const runAsk = async () => {
    if (askBusy) return;
    const trimmed = question.trim();
    if (!trimmed) {
      setStatus({ message: "Type a question first.", kind: "error" });
      return;
    }
    const files = [askFrontal, askLateral].filter((file): file is File => file !== null);
    const study = askStudy.trim();
    const buildForm = () => {
      const form = new FormData();
      form.append("question", trimmed);
      if (study) form.append("study_id", study);
      for (const file of files) form.append("files", file);
      return form;
    };

    const token = ++askToken.current;
    setAskBusy(true);
    setAskView(null);
    setStatus({
      message:
        files.length || study
          ? "Retrieving cases and building a grounded answer…"
          : "Searching reports and building a grounded answer…",
      kind: "busy",
    });

    try {
      if (streamEnabled) {
        try {
          const result = await streamAsk(buildForm(), {
            onSections: (event) => {
              if (token !== askToken.current) return;
              setAskView({
                phase: "stream",
                stream: {
                  sections: event.sections ?? [],
                  answer: "",
                  note: STREAM_INITIAL_NOTE,
                },
              });
            },
            onStart: () => {
              if (token !== askToken.current) return;
              const note = providerStreamNote();
              setAskView((previous) => {
                const stream: StreamView =
                  previous && previous.phase === "stream"
                    ? previous.stream
                    : { sections: [], answer: "", note: STREAM_INITIAL_NOTE };
                return { phase: "stream", stream: { ...stream, note } };
              });
            },
            onToken: (event) => {
              if (token !== askToken.current) return;
              const text = event.text ?? "";
              setAskView((previous) => {
                const stream: StreamView =
                  previous && previous.phase === "stream"
                    ? previous.stream
                    : { sections: [], answer: "", note: STREAM_INITIAL_NOTE };
                return {
                  phase: "stream",
                  stream: { ...stream, answer: stream.answer + text },
                };
              });
            },
          });
          if (token !== askToken.current) return;
          setAskView({ phase: "final", payload: result });
          setStatus(null);
        } catch (streamError) {
          if (token !== askToken.current) return;
          // HTTP errors (401/404/429/…) are authoritative and are not retried.
          if (streamError instanceof ApiError) {
            setAskView(null);
            setStatus({ message: errorMessage(streamError), kind: "error" });
            return;
          }
          // A stream that dropped after HTTP 200 falls back to POST /api/ask
          // so the request still completes.
          try {
            const payload = await askQuestion(buildForm());
            if (token !== askToken.current) return;
            setAskView({ phase: "final", payload });
            setStatus(null);
          } catch (fallbackError) {
            if (token !== askToken.current) return;
            setAskView(null);
            setStatus({ message: errorMessage(fallbackError), kind: "error" });
          }
        }
      } else {
        try {
          const payload = await askQuestion(buildForm());
          if (token !== askToken.current) return;
          setAskView({ phase: "final", payload });
          setStatus(null);
        } catch (error) {
          if (token !== askToken.current) return;
          setAskView(null);
          setStatus({ message: errorMessage(error), kind: "error" });
        }
      }
    } finally {
      if (token === askToken.current) setAskBusy(false);
    }
  };

  const handleSlotChange = (which: "frontal" | "lateral", file: File | null) => {
    const slot = file ? { file, url: URL.createObjectURL(file) } : null;
    if (which === "frontal") setFrontal(slot);
    else setLateral(slot);
  };

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      nextIndex = (index + 1) % TAB_DEFS.length;
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      nextIndex = (index - 1 + TAB_DEFS.length) % TAB_DEFS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = TAB_DEFS.length - 1;
    }
    if (nextIndex === null) return;
    event.preventDefault();
    const next = TAB_DEFS[nextIndex];
    onModeChange(next.mode);
    tabRefs.current[next.mode]?.focus();
  };

  const handleQuestionKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void runAsk();
    }
  };

  const shownStatus: BusyState = status ?? (bootError ? { message: bootError, kind: "error" } : null);

  return (
    <section
      className="section workbench"
      id="workbench"
      aria-labelledby="workbench-title"
      ref={sectionRef}
      tabIndex={-1}
    >
      <div className="container">
        <div className="section-head">
          <div className="section-head__copy">
            <h2 id="workbench-title">Workbench</h2>
            <p>
              Pick a dataset study, upload a radiograph, or ask a question. Retrieved
              cases, label counts and citations stay on this page so you can check each
              one.
            </p>
          </div>
        </div>

        <div className="wb ticks">
          <div className="wb__masthead">
            <div className="wb__intro">
              <span className="wb__kicker">
                <span className="wb__dot" aria-hidden="true" />
                Reading desk
              </span>
              <div className="wb__intro-body">
                <p className="wb__title">{DESK_COPY[mode].title}</p>
                <p className="wb__desc">{DESK_COPY[mode].body}</p>
              </div>
              <div className="wb__meta" aria-hidden="true">
                <span>Similar cases</span>
                <span>Label counts</span>
                <span>Cited answers</span>
              </div>
            </div>
            <div className="wb__field" aria-hidden="true">
              <WorkbenchField />
            </div>
          </div>

          <div className="tabs" role="tablist" aria-label="Input mode">
            <span ref={tabRuleRef} className="tab__rule" aria-hidden="true" />
            {TAB_DEFS.map(({ mode: tabMode, label, hint, Icon }, index) => {
              const active = tabMode === mode;
              return (
                <button
                  key={tabMode}
                  ref={(element) => {
                    tabRefs.current[tabMode] = element;
                  }}
                  id={`tab-${tabMode}`}
                  className="tab"
                  type="button"
                  role="tab"
                  aria-selected={active}
                  aria-controls={`panel-${tabMode}`}
                  tabIndex={active ? 0 : -1}
                  onClick={() => {
                    if (!active) onModeChange(tabMode);
                  }}
                  onKeyDown={(event) => handleTabKeyDown(event, index)}
                >
                  <span className="tab__icon-wrap" aria-hidden="true">
                    <Icon className="tab__icon" size={15} strokeWidth={1.75} />
                  </span>
                  <span className="tab__copy">
                    <span className="tab__label">{label}</span>
                    <span className="tab__hint">{hint}</span>
                  </span>
                  {active ? <span className="tab__dot" aria-hidden="true" /> : null}
                </button>
              );
            })}
          </div>

          {mode === "study" ? (
            <div
              className="mode-form"
              id="panel-study"
              role="tabpanel"
              aria-labelledby="tab-study"
              tabIndex={0}
            >
              <div className="form-row">
                <div className="field field--grow">
                  <label className="field__label" htmlFor="studyFilter">
                    Filter dataset studies
                  </label>
                  <input
                    id="studyFilter"
                    className="input"
                    type="text"
                    placeholder="Type a study ID, e.g. CXR1320"
                    autoComplete="off"
                    spellCheck={false}
                    value={filter}
                    onChange={(event: ChangeEvent<HTMLInputElement>) => setFilter(event.target.value)}
                  />
                </div>
                <div className="field field--wide">
                  <label className="field__label" htmlFor="studySelect">
                    Study ID (dropdown)
                  </label>
                  <div className="select-wrap">
                    <select
                      id="studySelect"
                      className="select"
                      value={effectiveSelectedId}
                      disabled={matches.length === 0}
                      aria-describedby="studyHint"
                      onChange={(event) => {
                        const studyId = event.target.value;
                        setSelectedId(studyId);
                        if (studyId) void loadStudy(studyId);
                      }}
                    >
                      {matches.length === 0 ? (
                        <option value="">
                          {studiesLoaded ? "No matching studies" : "Loading studies…"}
                        </option>
                      ) : (
                        matches.map((study) => (
                          <option key={study.study_id} value={study.study_id}>
                            {optionText(study)}
                          </option>
                        ))
                      )}
                    </select>
                    <ChevronDown className="select-wrap__icon" size={16} strokeWidth={1.75} aria-hidden="true" />
                  </div>
                </div>
                <div className="field field--k">
                  <label className="field__label" htmlFor="studyK">
                    Results
                  </label>
                  <input
                    id="studyK"
                    className="input"
                    type="number"
                    min={1}
                    max={50}
                    value={studyK}
                    onChange={(event) => setStudyK(event.target.value)}
                  />
                </div>
                <button
                  id="studyBtn"
                  className="btn"
                  type="button"
                  disabled={studyBusy || !studiesLoaded}
                  onClick={() => void runStudySearch()}
                >
                  <Search className="btn__icon" size={16} strokeWidth={1.75} aria-hidden="true" />
                  Find similar cases
                </button>
              </div>
              <p className="hint" id="studyHint">
                {studyHint}
              </p>
              <p className="hint">
                The query study is excluded from its own results. Its labels and report
                come from the IU X-Ray dataset and are shown beside the results for
                comparison.
              </p>
              {examples.length > 0 ? (
                <div className="examples">
                  <span>Try:</span>
                  {examples.map((study) => (
                    <button
                      key={study.study_id}
                      type="button"
                      className="example"
                      onClick={() => {
                        setFilter(study.study_id);
                        setSelectedId(study.study_id);
                        void loadStudy(study.study_id);
                      }}
                    >
                      {study.study_id}
                    </button>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}

          {mode === "upload" ? (
            <div
              className="mode-form"
              id="panel-upload"
              role="tabpanel"
              aria-labelledby="tab-upload"
              tabIndex={0}
            >
              <div className="uploads">
                <label className="drop" htmlFor="frontalInput">
                  <span className="drop__head">
                    <span className="drop__title">Frontal image</span>
                    <span className="drop__note">PNG, JPEG, BMP or TIFF</span>
                  </span>
                  <input
                    id="frontalInput"
                    className="file-input"
                    type="file"
                    accept={ACCEPT}
                    onChange={(event) => handleSlotChange("frontal", event.target.files?.[0] ?? null)}
                  />
                  {frontal ? (
                    <img className="drop__preview" src={frontal.url} alt="Frontal upload preview" />
                  ) : null}
                </label>
                <label className="drop" htmlFor="lateralInput">
                  <span className="drop__head">
                    <span className="drop__title">Lateral image (optional)</span>
                    <span className="drop__note">Second view, if available</span>
                  </span>
                  <input
                    id="lateralInput"
                    className="file-input"
                    type="file"
                    accept={ACCEPT}
                    onChange={(event) => handleSlotChange("lateral", event.target.files?.[0] ?? null)}
                  />
                  {lateral ? (
                    <img className="drop__preview" src={lateral.url} alt="Lateral upload preview" />
                  ) : null}
                </label>
              </div>
              <div className="form-row">
                <div className="field field--k">
                  <label className="field__label" htmlFor="uploadK">
                    Results
                  </label>
                  <input
                    id="uploadK"
                    className="input"
                    type="number"
                    min={1}
                    max={50}
                    value={uploadK}
                    onChange={(event) => setUploadK(event.target.value)}
                  />
                </div>
                <button
                  id="uploadBtn"
                  className="btn"
                  type="button"
                  disabled={uploadBusy}
                  onClick={() => void runUploadSearch()}
                >
                  <Search className="btn__icon" size={16} strokeWidth={1.75} aria-hidden="true" />
                  Find similar cases
                </button>
              </div>
              <p className="hint">
                One or two chest X-rays (frontal and/or lateral). The uploaded image is
                used only to find visually similar cases; no labels or probabilities are
                predicted for it.
              </p>
            </div>
          ) : null}

          {mode === "ask" ? (
            <div
              className="mode-form"
              id="panel-ask"
              role="tabpanel"
              aria-labelledby="tab-ask"
              tabIndex={0}
            >
              <div className="field">
                <label className="field__label" htmlFor="askQuestion">
                  Question
                </label>
                <textarea
                  id="askQuestion"
                  className="textarea"
                  placeholder="e.g. Do cases similar to this study also show a pleural effusion?"
                  spellCheck
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  onKeyDown={handleQuestionKeyDown}
                />
              </div>
              <div className="ask-extras">
                <div className="field">
                  <label className="field__label" htmlFor="askStudy">
                    Optional dataset study
                  </label>
                  <input
                    id="askStudy"
                    className="input"
                    type="text"
                    list="askStudyList"
                    placeholder="e.g. CXR1320"
                    autoComplete="off"
                    spellCheck={false}
                    value={askStudy}
                    onChange={(event) => setAskStudy(event.target.value)}
                  />
                  <datalist id="askStudyList">
                    {datalistStudies.map((study) => (
                      <option key={study.study_id} value={study.study_id} />
                    ))}
                  </datalist>
                </div>
                <label className="file-well" htmlFor="askFrontalInput">
                  <span className="field__label">Frontal image (optional)</span>
                  <input
                    id="askFrontalInput"
                    className="file-input"
                    type="file"
                    accept={ACCEPT}
                    onChange={(event) => setAskFrontal(event.target.files?.[0] ?? null)}
                  />
                </label>
                <label className="file-well" htmlFor="askLateralInput">
                  <span className="field__label">Lateral image (optional)</span>
                  <input
                    id="askLateralInput"
                    className="file-input"
                    type="file"
                    accept={ACCEPT}
                    onChange={(event) => setAskLateral(event.target.files?.[0] ?? null)}
                  />
                </label>
              </div>
              <div className="ask-actions">
                <label className="check" htmlFor="askStream">
                  <input
                    id="askStream"
                    className="check-input"
                    type="checkbox"
                    checked={streamEnabled}
                    onChange={(event) => setStreamEnabled(event.target.checked)}
                  />
                  Show answer as it is written
                </label>
                <button
                  id="askBtn"
                  className="btn"
                  type="button"
                  disabled={askBusy}
                  onClick={() => void runAsk()}
                >
                  Ask
                  <ArrowRight className="btn__icon" size={17} strokeWidth={1.75} aria-hidden="true" />
                </button>
              </div>
              <p className="hint">
                The answer is generated only from retrieved cases and computed label
                counts, and every sentence is verified before it is shown. With no image
                or study ID only the report-text section is used. It never diagnoses and
                never speaks about your own image.
              </p>
            </div>
          ) : null}

          {shownStatus ? <StatusNote message={shownStatus.message} kind={shownStatus.kind} /> : null}
        </div>

        {mode !== "ask" && queryStudy ? <DatasetQueryPanel study={queryStudy} /> : null}
        {mode !== "ask" && !queryStudy && uploadPreview ? (
          <UploadQueryPanel previews={uploadPreview} />
        ) : null}

        <div aria-live="polite">
          {mode !== "ask" && searchPayload ? <SearchResults payload={searchPayload} /> : null}
          {mode === "ask" && askView ? (
            askView.phase === "final" ? (
              <AskResult payload={askView.payload} />
            ) : (
              <div className="ask-results">
                <StreamingAnswer stream={askView.stream} />
                <RagEvidence sections={askView.stream.sections as RagSection[]} />
              </div>
            )
          ) : null}
        </div>
      </div>
    </section>
  );
}
