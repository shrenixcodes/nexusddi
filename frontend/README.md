# NexusDDI frontend

React + TypeScript + Vite dashboard for the NexusDDI API. See the
[repository root README](../README.md) for full setup, and [docs/api-guide.md](../docs/api-guide.md)
for the API this talks to.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build     # type-check + production build
npx oxlint        # lint
npm test          # unit tests
```

Set `VITE_API_BASE_URL` (see `../.env.example`) if the backend isn't at
`http://localhost:8000`.

## Structure

- `src/pages/` -- one file per route (Dashboard, Interaction Analysis, Polypharmacy, Graph,
  Model Evaluation).
- `src/components/` -- shared UI: drug search/selection, risk badges, evidence lists, the SVG
  graph view, loading/error/empty states.
- `src/services/api.ts` -- typed fetch wrapper for every backend endpoint.
- `src/types/api.ts` -- TypeScript types mirroring the backend's Pydantic schemas.
