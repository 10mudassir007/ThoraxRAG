import type { StatusResponse } from "../lib/types";
import { fmtInt, fmtPct } from "../lib/format";

export function Footer({
  status,
  state,
}: {
  status: StatusResponse | null;
  state: "loading" | "ready" | "error";
}) {
  return (
    <footer className="site-footer" id="footer">
      <div className="container">
        {state === "loading" ? (
          <p>Loading…</p>
        ) : state === "error" || !status ? (
          <p>Service information is currently unavailable.</p>
        ) : (
          <FooterDetails status={status} />
        )}
      </div>
    </footer>
  );
}

function FooterDetails({ status }: { status: StatusResponse }) {
  const share = status.label_share;
  return (
    <>
      <div className="site-footer__meta">
        <span>
          <strong>ThoraxRAG</strong> · Similar-case retrieval over IU X-Ray chest radiographs
        </span>
        <span>{fmtInt(status.studies_in_dropdown)} studies available for search</span>
      </div>

      {share ? (
        <p className="footer-stat">
          For a query showing finding L, on average <strong>{fmtPct(share.share)}</strong> of
          the top 10 results also carry L (chance: <strong>{fmtPct(share.chance)}</strong>).{" "}
          <span className="u-muted">
            Measured across {Number(share.n_labels)} findings and {fmtInt(share.n_queries)}{" "}
            queries.
          </span>
        </p>
      ) : (
        <p className="footer-stat">Label-sharing benchmark currently unavailable.</p>
      )}

      <p className="product-note">
        <strong>Supervised clinical decision support.</strong> Similarity scores are not
        probabilities. Labels and reports belong to the retrieved IU X-Ray cases, not to
        the query image. Every output requires expert review; this is not a cleared
        medical device.
      </p>
    </>
  );
}
