import type { MoleculeProfileResponse, PairCompareResponse } from "../types/api";
import { MoleculeViewer3D } from "./MoleculeViewer3D";

function SvgImage({ svg, alt }: { svg: string | null; alt: string }) {
  if (!svg) return <p className="mol-card__empty-note">2D structure unavailable.</p>;
  return (
    <img
      className="mol-2d__img"
      src={`data:image/svg+xml;utf8,${encodeURIComponent(svg)}`}
      alt={alt}
    />
  );
}

export function DrugStructureSection({ profile }: { profile: MoleculeProfileResponse }) {
  if (!profile.valid) {
    return (
      <section className="section">
        <h2>Chemical structure &amp; profile</h2>
        <p>No valid SMILES structure is on file for this entry.</p>
      </section>
    );
  }

  return (
    <section className="section">
      <h2>Chemical structure &amp; profile</h2>
      <div className="mol-grid">
        <div className="mol-card">
          <div className="mol-card__head">
            <strong>2D skeletal diagram</strong>
            {profile.formula && <span className="mol-card__hint">{profile.formula}</span>}
          </div>
          <SvgImage svg={profile.svg_2d} alt={`2D chemical structure of ${profile.name ?? "drug"}`} />
        </div>
        <MoleculeViewer3D
          title={profile.name ?? profile.drug_id ?? "3D conformer"}
          molblock={profile.molblock_3d}
          height={230}
        />
      </div>

      {profile.descriptors && (
        <dl className="facts mol-facts">
          <div>
            <dt>Molecular weight</dt>
            <dd>{profile.descriptors.MolWt.toFixed(2)} g/mol</dd>
          </div>
          <div>
            <dt>LogP · TPSA</dt>
            <dd>
              {profile.descriptors.MolLogP.toFixed(2)} · {profile.descriptors.TPSA.toFixed(1)} Å²
            </dd>
          </div>
          <div>
            <dt>H-bond donors / acceptors</dt>
            <dd>
              {profile.descriptors.HDonors} / {profile.descriptors.HAcceptors} (rotatable:{" "}
              {profile.descriptors.RotatableBonds})
            </dd>
          </div>
          {profile.bond_summary && (
            <div>
              <dt>Composition</dt>
              <dd>{profile.bond_summary}</dd>
            </div>
          )}
          <div>
            <dt>SMILES</dt>
            <dd className="mol-smiles">
              <code>{profile.smiles}</code>
            </dd>
          </div>
        </dl>
      )}

      {profile.functional_groups.length > 0 && (
        <div>
          <h3>Detected functional groups</h3>
          <ul className="badge-list">
            {profile.functional_groups.map((fg) => (
              <li key={fg} className="pill">
                {fg}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <h3>RDKit Brenk / PAINS alerts</h3>
        {profile.brenk_pains_alerts.length > 0 ? (
          <ul className="badge-list">
            {profile.brenk_pains_alerts.map((alert) => (
              <li key={alert} className="pill pill--warn">
                {alert}
              </li>
            ))}
          </ul>
        ) : (
          <p className="mol-card__empty-note">No Brenk or PAINS structural alerts detected.</p>
        )}
      </div>
    </section>
  );
}

export function PairStructureSection({ comparison }: { comparison: PairCompareResponse }) {
  const nameA = comparison.drug_a.name ?? comparison.drug_a.drug_id ?? "Drug A";
  const nameB = comparison.drug_b.name ?? comparison.drug_b.drug_id ?? "Drug B";

  return (
    <section className="section">
      <h2>Shared chemical motifs (2D &amp; 3D)</h2>
      <p>
        {comparison.shared_r2_bits} shared radius-2 Morgan bits
        {comparison.tanimoto_similarity !== null
          ? ` · Tanimoto similarity ${comparison.tanimoto_similarity.toFixed(3)}`
          : ""}
        .
      </p>
      <div className="mol-grid">
        <div className="mol-card">
          <div className="mol-card__head">
            <strong>{nameA}</strong>
            <span className="mol-card__hint">2D shared motifs</span>
          </div>
          <SvgImage svg={comparison.svg_2d_a} alt={`2D structure of ${nameA}`} />
        </div>
        <div className="mol-card">
          <div className="mol-card__head">
            <strong>{nameB}</strong>
            <span className="mol-card__hint">2D shared motifs</span>
          </div>
          <SvgImage svg={comparison.svg_2d_b} alt={`2D structure of ${nameB}`} />
        </div>
      </div>

      <div className="mol-grid">
        <MoleculeViewer3D
          title={`${nameA} · 3D`}
          molblock={comparison.drug_a.molblock_3d}
          highlightAtoms={comparison.highlight_atoms_a}
          height={230}
        />
        <MoleculeViewer3D
          title={`${nameB} · 3D`}
          molblock={comparison.drug_b.molblock_3d}
          highlightAtoms={comparison.highlight_atoms_b}
          height={230}
        />
      </div>

      <p className="mol-note">{comparison.structure_note}</p>
    </section>
  );
}
