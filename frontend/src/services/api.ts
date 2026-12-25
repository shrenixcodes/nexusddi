import type {
  DrugDetail,
  DrugSearchResponse,
  InteractionPredictResponse,
  ModelInfoResponse,
  ModelMetricsResponse,
  NetworkResponse,
  PolypharmacyAnalyzeResponse,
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

export function searchDrugs(query: string, limit = 20): Promise<DrugSearchResponse> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  return request(`/api/v1/drugs/search?${params.toString()}`);
}

export function getDrug(drugId: string): Promise<DrugDetail> {
  return request(`/api/v1/drugs/${encodeURIComponent(drugId)}`);
}

export function getDrugNeighbors(drugId: string, limit = 30): Promise<DrugSearchResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  return request(`/api/v1/drugs/${encodeURIComponent(drugId)}/neighbors?${params.toString()}`);
}

export function getNetwork(): Promise<NetworkResponse> {
  return request("/api/v1/network");
}

export function predictInteraction(
  drugA: string,
  drugB: string,
): Promise<InteractionPredictResponse> {
  return request("/api/v1/interactions/predict", {
    method: "POST",
    body: JSON.stringify({ drug_a: drugA, drug_b: drugB }),
  });
}

export function analyzePolypharmacy(drugIds: string[]): Promise<PolypharmacyAnalyzeResponse> {
  return request("/api/v1/polypharmacy/analyze", {
    method: "POST",
    body: JSON.stringify({ drug_ids: drugIds }),
  });
}

export function getModelInfo(): Promise<ModelInfoResponse> {
  return request("/api/v1/model/info");
}

export function getModelMetrics(): Promise<ModelMetricsResponse> {
  return request("/api/v1/model/metrics");
}
