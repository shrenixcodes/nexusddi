import type {
  BenchmarksResponse,
  InteractionPredictRequest,
  InteractionPredictResponse,
  ModelInfoResponse,
  ModelMetricsResponse,
  MoleculeProfileResponse,
  NetworkResponse,
  PairCompareResponse,
  PolypharmacyAnalyzeResponse,
  RegimenEntryInput,
  VariantsResponse,
} from "../types/api";

const BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new ApiError(0, "Could not reach the NexusDDI API. Is the backend running?");
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : response.statusText;
    throw new ApiError(response.status, detail || `Request failed (${response.status})`);
  }

  return response.json() as Promise<T>;
}

function querySuffix(params: Record<string, string | undefined | null>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v) qs.set(k, v);
  }
  const encoded = qs.toString();
  return encoded ? `?${encoded}` : "";
}

export function getVariants(): Promise<VariantsResponse> {
  return request("/api/v1/variants");
}

export function getNetwork(variant?: string): Promise<NetworkResponse> {
  return request(`/api/v1/network${querySuffix({ variant })}`);
}

export function predictInteraction(
  drugAOrPayload: string | InteractionPredictRequest,
  drugB?: string,
  variant?: string,
): Promise<InteractionPredictResponse> {
  const payload: InteractionPredictRequest =
    typeof drugAOrPayload === "string"
      ? { drug_a: drugAOrPayload, drug_b: drugB, variant }
      : drugAOrPayload;
  return request("/api/v1/interactions/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function analyzePolypharmacy(
  drugIdsOrPayload:
    | string[]
    | { drugIds?: string[]; drugs?: RegimenEntryInput[]; variant?: string },
  variant?: string,
): Promise<PolypharmacyAnalyzeResponse> {
  const payload = Array.isArray(drugIdsOrPayload)
    ? { drug_ids: drugIdsOrPayload, variant }
    : {
        drug_ids: drugIdsOrPayload.drugIds ?? [],
        drugs: drugIdsOrPayload.drugs,
        variant: drugIdsOrPayload.variant ?? variant,
      };
  return request("/api/v1/polypharmacy/analyze", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getMoleculeProfile(params: {
  drugId?: string;
  smiles?: string;
  variant?: string;
}): Promise<MoleculeProfileResponse> {
  return request(
    `/api/v1/molecules/profile${querySuffix({
      drug_id: params.drugId,
      smiles: params.smiles,
      variant: params.variant,
    })}`,
  );
}

export function comparePairStructures(payload: {
  drug_a?: string;
  drug_b?: string;
  drug_a_smiles?: string;
  drug_b_smiles?: string;
  variant?: string;
}): Promise<PairCompareResponse> {
  return request("/api/v1/molecules/pair-compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getModelInfo(variant?: string): Promise<ModelInfoResponse> {
  return request(`/api/v1/model/info${querySuffix({ variant })}`);
}

export function getModelMetrics(variant?: string): Promise<ModelMetricsResponse> {
  return request(`/api/v1/model/metrics${querySuffix({ variant })}`);
}

export function getModelBenchmarks(): Promise<BenchmarksResponse> {
  return request("/api/v1/model/benchmarks");
}
