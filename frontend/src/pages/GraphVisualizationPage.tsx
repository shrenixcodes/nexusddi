import { useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { DegreeHistogram } from "../components/DegreeHistogram";
import { DrugBall } from "../components/DrugBall";
import { DrugField } from "../components/DrugField";
import { DrugChip } from "../components/DrugLink";
import { ErrorNotice, Pending } from "../components/Notice";
import { DrugStructureSection } from "../components/StructurePanels";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import type { Drug, NetworkModel } from "../network/model";
import { busierThan, partnersByGroup, similarDrugs } from "../network/model";
import { pairPath, storyPath } from "../paths";
import { getMoleculeProfile } from "../services/api";
import { useNetwork } from "../state/network";
import { pointsAt, useStageFocus, WHOLE_NETWORK } from "../state/stage";
import { useVariant } from "../state/variant";

const SHOWN_PARTNERS = 12;
const SIMILAR = 6;

function narrative(model: NetworkModel, drug: Drug): string {
  if (drug.degree === 0) {
    return `${drug.name} has no recorded interactions in this data. That only means none were recorded, not that it has none.`;
  }
  const share = Math.round(busierThan(model, drug) * 100);
  const compared =
    drug.degree > model.medianDegree
      ? `more than the typical drug here, which has ${model.medianDegree}`
      : drug.degree < model.medianDegree
        ? `fewer than the typical drug here, which has ${model.medianDegree}`
        : "as many as the typical drug here";
  const plural = drug.degree === 1 ? "interaction" : "interactions";
  return `${drug.name} has ${drug.degree} recorded ${plural}, ${compared}. That makes it busier than ${share}% of the ${model.drugs.length} drugs.`;
}

function groupLine(model: NetworkModel, drug: Drug): string | null {
  if (drug.group === null) return "It is not part of any group.";
  const group = model.groups[drug.group];
  if (group.hub === drug) {
    return `It sits in the middle of a group of ${group.size} drugs that tend to interact with the same partners.`;
  }
  return `It belongs to the group of ${group.size} drugs around ${group.hub.name}.`;
}

function Partners({ model, drug }: { model: NetworkModel; drug: Drug }) {
  const [filter, setFilter] = useState("");
  const [all, setAll] = useState(false);
  const wanted = filter.trim().toLowerCase();
  const partners = model.partners[drug.index].filter(
    (partner) =>
      !wanted ||
      partner.name.toLowerCase().includes(wanted) ||
      partner.id.toLowerCase().includes(wanted),
  );
  const shown = all || wanted ? partners : partners.slice(0, SHOWN_PARTNERS);
  return (
    <section className="section">
      <h2>Every recorded interaction</h2>
      {model.partners[drug.index].length > SHOWN_PARTNERS && (
        <label className="filter">
          <span className="visually-hidden">Filter the interactions</span>
          <input
            type="search"
            placeholder={`Filter ${model.partners[drug.index].length} drugs`}
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>
      )}
      <ul className="rows">
        {shown.map((partner) => (
          <li key={partner.id} className="partner-row" {...pointsAt(partner)}>
            <DrugBall drug={partner} maxDegree={model.maxDegree} />
            <Link className="partner-row__name" to={storyPath(partner)} title={partner.name}>
              {partner.name}
            </Link>
            <Link className="partner-row__check" to={pairPath(drug, partner)}>
              Check pair<span className="visually-hidden"> with {partner.name}</span>
            </Link>
          </li>
        ))}
      </ul>
      {partners.length === 0 && <p>No recorded partner matches “{filter}”.</p>}
      {!wanted && partners.length > SHOWN_PARTNERS && (
        <button type="button" className="text-button" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${partners.length}`}
        </button>
      )}
    </section>
  );
}

function Story({ model, drug }: { model: NetworkModel; drug: Drug }) {
  const navigate = useNavigate();
  const { selected: variant } = useVariant();
  usePageTitle(drug.name);
  useStageFocus(useMemo(() => ({ kind: "drug", drug }) as const, [drug]));
  const groups = useMemo(() => partnersByGroup(model, drug), [model, drug]);
  const similar = useMemo(() => similarDrugs(model, drug, SIMILAR), [model, drug]);

  const loadProfile = useMemo(
    () => () => getMoleculeProfile({ drugId: drug.id, variant }),
    [drug.id, variant],
  );
  const profileReq = useRequest(loadProfile);

  return (
    <article>
      <Link className="back-link" to="/graph">
        The whole network
      </Link>
      <h1 className="story__name" title={drug.name}>
        {drug.name}
      </h1>
      <p className="story__facts">
        <span>ID: {drug.id}</span>
        {drug.formula && <span>{drug.formula}</span>}
        {profileReq.status === "ready" && (
          <span>{profileReq.data.is_cold_drug ? "Held-out cold drug" : "Training-seen catalog"}</span>
        )}
      </p>
      <p className="lead">
        {narrative(model, drug)} {groupLine(model, drug)}
      </p>

      {profileReq.status === "ready" && <DrugStructureSection profile={profileReq.data} />}

      <section className="section">
        <h2>Where it stands</h2>
        <DegreeHistogram model={model} drug={drug} />
      </section>

      <section className="section">
        <h2>Check it with another drug</h2>
        <div className="story__check">
          <DrugField
            key={drug.id}
            model={model}
            label={`Drug to check with ${drug.name}`}
            placeholder="Search by name or drug ID"
            value={null}
            exclude={[drug]}
            onChange={(other) => navigate(pairPath(drug, other))}
          />
        </div>
      </section>

      {groups.length > 1 && (
        <section className="section">
          <h2>Its partners, by group</h2>
          <ul className="rows">
            {groups.map(({ group, members }) => (
              <li
                key={group?.hub.id ?? "none"}
                className="group-row"
                title={`${members.length} of its partners`}
                {...(group ? pointsAt(group.hub) : {})}
              >
                <span>{group ? `Around ${group.hub.name}` : "In no group"}</span>
                <span
                  className="group-row__bar"
                  style={{ width: `${(members.length / drug.degree) * 100}%` }}
                />
                <strong>{members.length}</strong>
              </li>
            ))}
          </ul>
        </section>
      )}

      {similar.length > 0 && (
        <section className="section">
          <h2>Drugs with similar partners</h2>
          <p>These share the most recorded partners with {drug.name}.</p>
          <ul className="chips">
            {similar.map(({ drug: other, shared }) => (
              <li key={other.id} title={`${shared} partners in common`}>
                <DrugChip drug={other} maxDegree={model.maxDegree} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {drug.degree > 0 && <Partners key={drug.id} model={model} drug={drug} />}
    </article>
  );
}

function Overview({ model }: { model: NetworkModel }) {
  const navigate = useNavigate();
  usePageTitle("The network");
  useStageFocus(WHOLE_NETWORK);
  const isolated = model.drugs.filter((drug) => drug.degree === 0);
  const ungrouped = model.drugs.filter((drug) => drug.group === null).length;

  return (
    <>
      <h1>The network</h1>
      <p className="lead">
        {model.drugs.length} drugs and {model.interactionCount.toLocaleString()} recorded
        interactions. Drugs that interact with the same partners sit together in groups. Click any
        drug in the network, or find one here, to read its story, 2D structure, and 3D conformer.
      </p>
      <div className="story__check">
        <DrugField
          model={model}
          label="Find a drug"
          placeholder="Search by name or drug ID"
          value={null}
          onChange={(drug) => navigate(storyPath(drug))}
        />
      </div>

      <section className="section">
        <h2>Groups</h2>
        <ul className="rows">
          {model.groups.map(({ hub, size }) => (
            <li key={hub.id} className="partner-row" {...pointsAt(hub)}>
              <DrugBall drug={hub} maxDegree={model.maxDegree} />
              <Link className="partner-row__name" to={storyPath(hub)} title={hub.name}>
                Around {hub.name}
              </Link>
              <span className="partner-row__count">{size} drugs</span>
            </li>
          ))}
        </ul>
        {ungrouped > 0 && <p>{ungrouped} drugs belong to no group.</p>}
      </section>

      {isolated.length > 0 && (
        <section className="section">
          <h2>Drugs with nothing on record</h2>
          <p>
            These {isolated.length} drugs have no recorded interactions. The model can still score
            them, but has little to go on.
          </p>
          <ul className="chips">
            {isolated.map((drug) => (
              <li key={drug.id}>
                <DrugChip drug={drug} maxDegree={model.maxDegree} />
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

function NetworkPage({ model }: { model: NetworkModel }) {
  const id = useSearchParams()[0].get("drug");
  if (!id) return <Overview model={model} />;
  const drug = model.byId.get(id);
  if (!drug) {
    return (
      <>
        <ErrorNotice title={`${id} is not in the data`}>
          <p>Pick one of the {model.drugs.length} drugs below instead.</p>
        </ErrorNotice>
        <Overview model={model} />
      </>
    );
  }
  return <Story key={drug.id} model={model} drug={drug} />;
}

export function GraphVisualizationPage() {
  const network = useNetwork();
  return network.status === "ready" ? (
    <NetworkPage model={network.data} />
  ) : (
    <Pending request={network} what="the drug network" />
  );
}
