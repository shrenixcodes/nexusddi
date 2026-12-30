import { useMemo, useState } from "react";
import { MetricDumbbell, MetricTable } from "../components/MetricDumbbell";
import { ErrorNotice, NoModelNotice, Pending, WarningsBanner } from "../components/Notice";
import { VariantPicker } from "../components/VariantPicker";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import { getModelBenchmarks, getModelInfo, getModelMetrics } from "../services/api";
import { useVariant } from "../state/variant";
import type {
  BenchmarksResponse,
  EvaluationRun,
  ModelInfoResponse,
  ModelMetricsResponse,
  SeverityMetrics,
  SliceMetrics,
} from "../types/api";

const SLICE_LABELS: Record<string, string> = {
  "1_cold": "One drug unseen",
  "2_cold": "Both drugs unseen",
};

const SPLIT_LABELS: Record<string, string> = {
  biosnap_cold_test: "BioSNAP Cold Test",
  biosnap_warm_test: "BioSNAP Warm Test",
  drugbank_heldout_test: "DrugBank Held-Out",
  cold_test: "Cold Test",
  warm_test: "Warm Test",
};

const MODEL_LABELS: Record<string, string> = {
  logistic_regression: "Logistic Regression baseline",
  rgcn_only: "KG RGCN-only ablation",
  gat_only: "Molecular GAT-only ablation",
  hybrid_fusion: "NexusDDI Hybrid Fusion",
};

const sliceLabel = (name: string) => SLICE_LABELS[name] ?? name;
const fmt = (v: number | null | undefined, digits = 3) =>
  v === null || v === undefined ? "—" : v.toFixed(digits);

function Facts({ info, metrics }: { info: ModelInfoResponse; metrics: ModelMetricsResponse }) {
  return (
    <dl className="facts">
      <div>
        <dt>Served variant</dt>
        <dd>{info.variant_label ?? info.served_variant ?? "Standard (BioSNAP)"}</dd>
      </div>
      <div>
        <dt>Kind</dt>
        <dd>{info.architecture}</dd>
      </div>
      <div>
        <dt>Drugs it knows</dt>
        <dd>{info.n_drugs_known.toLocaleString()}</dd>
      </div>
      <div>
        <dt>Held out of training</dt>
        <dd>{info.n_cold_drugs.toLocaleString()} drugs</dd>
      </div>
      <div>
        <dt>Recorded interactions</dt>
        <dd>{info.n_recorded_interactions.toLocaleString()} pairs</dd>
      </div>
      {info.feature_dim !== null && (
        <div>
          <dt>Numbers per drug</dt>
          <dd>{info.feature_dim.toLocaleString()}</dd>
        </div>
      )}
      {info.threshold !== null && (
        <div>
          <dt>Flagging threshold</dt>
          <dd>{info.threshold.toFixed(4).replace(/\.?0+$/, "")}</dd>
        </div>
      )}
      <div>
        <dt>Phase 2 encoder flags</dt>
        <dd>
          Missing-modality gating: {info.use_missing_modality ? "on" : "off"} · Bidirectional KG:{" "}
          {info.add_reverse_edges ? "on" : "off"}
        </dd>
      </div>
      {metrics.epochs_run !== null && (
        <div>
          <dt>Training rounds</dt>
          <dd>
            {metrics.epochs_run}
            {metrics.best_epoch !== null && `, best at ${metrics.best_epoch}`}
          </dd>
        </div>
      )}
    </dl>
  );
}

function Severity({ severity }: { severity: SeverityMetrics }) {
  const accuracy = severity.accuracy;
  return (
    <section className="section">
      <h2>How severe, and how sure</h2>
      <p>
        The decoder also guesses a severity band for each pair. It is right{" "}
        {accuracy === null ? "an unrecorded share" : `${Math.round(accuracy * 100)}%`} of the time
        across three bands, so it is close to guessing and is published as exploratory. Read it as a
        hint about which flagged pairs to look up first, never as a clinical grading.
      </p>
      {severity.macro_f1 !== null && (
        <p>Macro F1 across the three bands is {severity.macro_f1.toFixed(3)}.</p>
      )}
    </section>
  );
}

function Run({ run }: { run: EvaluationRun }) {
  const [asTable, setAsTable] = useState(false);
  const easier = run.slices.find((slice) => slice.name === "1_cold");
  const harder = run.slices.find((slice) => slice.name === "2_cold");

  return (
    <section className="section">
      <div className="section__head">
        <h2>Where it holds up, and where it slips</h2>
      </div>
      <p>
        {run.overall.n.toLocaleString()} held-out pairs, none of them seen in training. Higher is
        better for every metric.
      </p>
      {harder && easier ? (
        <>
          {asTable ? (
            <MetricTable
              from={harder}
              to={easier}
              fromLabel={`${sliceLabel("2_cold")} (${harder.n.toLocaleString()} pairs)`}
              toLabel={`${sliceLabel("1_cold")} (${easier.n.toLocaleString()} pairs)`}
            />
          ) : (
            <MetricDumbbell
              from={harder}
              to={easier}
              fromLabel={`${sliceLabel("2_cold")} (${harder.n.toLocaleString()} pairs)`}
              toLabel={`${sliceLabel("1_cold")} (${easier.n.toLocaleString()} pairs)`}
            />
          )}
          <button type="button" className="text-button" onClick={() => setAsTable(!asTable)}>
            {asTable ? "Show as a chart" : "Show as a table"}
          </button>
          <p>
            Pairs where one drug is new to the model rank well. Pairs where both are new fall off,
            because nothing in the interaction graph anchors either side and only the molecules are
            left to go on. That gap is the honest limit of this model.
          </p>
        </>
      ) : (
        <SliceList slices={run.slices} />
      )}
    </section>
  );
}

function SliceList({ slices }: { slices: SliceMetrics[] }) {
  if (slices.length === 0) return <p>No per-slice results were saved.</p>;
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Slice</th>
            <th scope="col">Pairs</th>
            <th scope="col">AUROC</th>
            <th scope="col">AUPRC</th>
          </tr>
        </thead>
        <tbody>
          {slices.map((slice) => (
            <tr key={slice.name}>
              <th scope="row">{sliceLabel(slice.name)}</th>
              <td>{slice.n.toLocaleString()}</td>
              <td>{slice.auc === null ? "none" : slice.auc.toFixed(3)}</td>
              <td>{slice.auprc === null ? "none" : slice.auprc.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BenchmarksSections({ benchmarks }: { benchmarks: BenchmarksResponse }) {
  const { dataset_cleanup: dc, cross_db_enrichment: cdb } = benchmarks;
  return (
    <>
      {benchmarks.phase2_ablations.length > 0 && (
        <section className="section">
          <h2>Phase 2 converged GPU ablations (A / B / C)</h2>
          <p>
            Converged on CUDA across BioSNAP-only (<code>A</code>), multi-source BioSNAP + DrugBank
            masked severity (<code>B</code>), and missing-structure gating (<code>C</code>).
            Multi-source training expands coverage to{" "}
            {dc.unified_drugs?.toLocaleString() ?? "4,800"} unified drugs (
            {dc.unified_drugs_with_smiles?.toLocaleString() ?? "4,093"} with SMILES,{" "}
            {dc.unified_drugs_missing_smiles?.toLocaleString() ?? "707"} routed through the learned
            missing-modality token) across {dc.edges_after?.toLocaleString() ?? "1,568,064"} clean
            edges after removing {dc.self_loops_removed ?? 11} self-loops.
          </p>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Variant</th>
                  <th scope="col">Split</th>
                  <th scope="col">Pairs</th>
                  <th scope="col">AUROC</th>
                  <th scope="col">AUPRC</th>
                  <th scope="col">F1@val</th>
                  <th scope="col">Brier</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.phase2_ablations.flatMap((variant) =>
                  variant.splits.map((s, idx) => (
                    <tr key={`${variant.id}-${s.split}`}>
                      <th scope="row">
                        {idx === 0 ? (
                          <>
                            {variant.label}
                            <span className="data-table__note">
                              {variant.n_drugs.toLocaleString()} drugs · best epoch{" "}
                              {variant.best_epoch ?? "—"} · t={fmt(variant.val_tuned_threshold)}
                              {variant.use_missing_modality ? " · missing-modality gate" : ""}
                            </span>
                          </>
                        ) : (
                          <span className="data-table__note">{variant.label}</span>
                        )}
                      </th>
                      <td>{SPLIT_LABELS[s.split] ?? s.split}</td>
                      <td>{s.n.toLocaleString()}</td>
                      <td>{fmt(s.auroc)}</td>
                      <td>{fmt(s.auprc)}</td>
                      <td>{fmt(s.f1_val_tuned)}</td>
                      <td>{fmt(s.brier_val_tuned)}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {benchmarks.review1_ablations.length > 0 && (
        <section className="section">
          <h2>Baseline &amp; encoder branch ablations</h2>
          <p>
            Comparing the 209-feature logistic regression baseline against zeroing either the KG or
            molecular encoder branch on the exact same BioSNAP split.
          </p>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Split</th>
                  <th scope="col">AUROC</th>
                  <th scope="col">AUPRC</th>
                  <th scope="col">F1@0.36</th>
                  <th scope="col">Brier</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.review1_ablations.map((row) => (
                  <tr key={`${row.model}-${row.split}`}>
                    <th scope="row">{MODEL_LABELS[row.model] ?? row.model}</th>
                    <td>{SPLIT_LABELS[row.split] ?? row.split}</td>
                    <td>{fmt(row.auroc)}</td>
                    <td>{fmt(row.auprc)}</td>
                    <td>{fmt(row.f1_at_threshold)}</td>
                    <td>{fmt(row.brier)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {cdb.n_external_pairs && (
        <section className="section">
          <h2>Cross-database &amp; KG enrichment audit</h2>
          <p>
            Zero-shot blind evaluation on {cdb.n_external_pairs.toLocaleString()} external DrugBank
            pairs sits near chance (baseline AUROC {fmt(cdb.baseline_auroc)}, AUPRC{" "}
            {fmt(cdb.baseline_auprc)}). Enriching{" "}
            {cdb.unseen_drugs_enriched?.toLocaleString() ?? "989"} of{" "}
            {cdb.unseen_external_drugs?.toLocaleString() ?? "1,380"} unseen drugs with{" "}
            {cdb.n_edge_rows?.toLocaleString() ?? "41,677"} ChEMBL/PubChem drug-protein edges (no
            DDI leakage) gave AUROC {fmt(cdb.enriched_auroc)} (delta{" "}
            {fmt(cdb.delta_auroc, 4)}) without retraining, confirming that zero-shot KG padding
            cannot substitute for joint multi-source training and why the UI displays domain-shift
            warnings plus a ±0.10 abstention band.
          </p>
        </section>
      )}

      {benchmarks.sota_comparison.length > 0 && (
        <section className="section">
          <h2>Published SOTA context</h2>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Method</th>
                  <th scope="col">Task &amp; dataset</th>
                  <th scope="col">Key metrics &amp; contrast</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.sota_comparison.map((row) => (
                  <tr key={row.method}>
                    <th scope="row">
                      {row.method}
                      <span className="data-table__note">{row.core_representation}</span>
                    </th>
                    <td>
                      {row.task}
                      <span className="data-table__note">{row.dataset}</span>
                    </td>
                    <td>
                      {row.key_metrics}
                      <span className="data-table__note">{row.limitation_contrast}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}

function Evaluation({
  metrics,
  info,
  benchmarks,
}: {
  metrics: ModelMetricsResponse;
  info: ModelInfoResponse;
  benchmarks: BenchmarksResponse | null;
}) {
  const run = metrics.runs[0];
  const overall = run.overall.auc;

  return (
    <>
      <h1>How the model was tested</h1>
      <VariantPicker />
      <WarningsBanner
        warnings={[...(info.domain_shift_warnings ?? []), ...(info.warnings ?? [])]}
        fallbackReason={info.fallback_applied ? info.fallback_reason : null}
      />
      {overall !== null && (
        <p className="lead">
          Shown one recorded pair and one random pair, both built from drugs it never trained on,
          the served model scores the recorded pair higher {Math.round(overall * 100)}% of the time.
        </p>
      )}

      <Run run={run} />
      {metrics.severity && <Severity severity={metrics.severity} />}

      <section className="section">
        <h2>About this model</h2>
        <Facts info={info} metrics={metrics} />
        <h3>How the pairs were split</h3>
        <p>
          Whole drugs were held back rather than single pairs, so a drug in the test set appears
          nowhere in training. That is the harder split, and it is the one that matches asking about
          a drug the model has never been shown.
        </p>
        {metrics.notes && (
          <>
            <h3>Keep in mind</h3>
            <p>{metrics.notes}</p>
          </>
        )}
      </section>

      {benchmarks && <BenchmarksSections benchmarks={benchmarks} />}
    </>
  );
}

export function ModelEvaluationPage() {
  usePageTitle("The model");
  const { selected: variant } = useVariant();
  const loadModel = useMemo(
    () => () =>
      Promise.all([
        getModelMetrics(variant),
        getModelInfo(variant),
        getModelBenchmarks().catch(() => null),
      ]),
    [variant],
  );
  const request = useRequest(loadModel);
  if (request.status !== "ready") return <Pending request={request} what="the model's results" />;
  const [metrics, info, benchmarks] = request.data;
  if (!metrics.model_available || !info.model_available) {
    return (
      <>
        <h1>How the model was tested</h1>
        <VariantPicker />
        <NoModelNotice />
      </>
    );
  }
  if (metrics.runs.length === 0) {
    return (
      <>
        <h1>How the model was tested</h1>
        <VariantPicker />
        <ErrorNotice title="No test results yet">
          <p>
            The model is loaded, but its checkpoint carries no evaluation numbers. Run{" "}
            <code>python train.py</code> again to produce them.
          </p>
        </ErrorNotice>
        {benchmarks && <BenchmarksSections benchmarks={benchmarks} />}
      </>
    );
  }
  return <Evaluation metrics={metrics} info={info} benchmarks={benchmarks} />;
}
