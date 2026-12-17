import type { StudyInfo } from "../lib/types";
import { Chips, ReportBlock, Thumbs } from "./ui";

export function DatasetQueryPanel({ study }: { study: StudyInfo }) {
  return (
    <section className="frame ticks" aria-label="Query study">
      <div className="frame__head">
        <h3 className="frame__title">
          Query study <code>{study.study_id}</code>
        </h3>
        <span className="pill">From the IU X-Ray dataset</span>
      </div>
      <div className="frame__body">
        <p className="hint">
          These labels and this report come from the IU X-Ray dataset for the query study
          and are shown for comparison only.
        </p>
        <Chips labels={study.labels} />
        <ReportBlock findings={study.findings} impression={study.impression} />
        <Thumbs images={study.images} />
      </div>
    </section>
  );
}

export interface UploadPreview {
  url: string;
  name: string;
}

export function UploadQueryPanel({ previews }: { previews: UploadPreview[] }) {
  const single = previews.length === 1;
  return (
    <section className="frame ticks" aria-label="Uploaded query">
      <div className="frame__head">
        <h3 className="frame__title">Uploaded query</h3>
        <span className="pill">No labels for uploads</span>
      </div>
      <div className="frame__body">
        <p className="hint">
          The uploaded image is used only to find visually similar cases. Labels and
          reports below belong to the retrieved cases, never to your image.
        </p>
        <div className={`thumbs${single ? " thumbs--single" : ""}`}>
          {previews.map((preview) => (
            <div
              key={preview.url}
              className={`thumb${single ? " thumb--single" : ""}`}
            >
              <img src={preview.url} alt={`Uploaded query image: ${preview.name}`} />
              <span className="thumb__view" title={preview.name}>
                {preview.name}
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
