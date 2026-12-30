# NexusDDI frontend

React + TypeScript + Vite workspace for the NexusDDI API. Every page sits beside a live 3D
drug network (three.js) that follows what the page is about. See the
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

- `src/pages/` -- one file per route: Home (`/`), Pair (`/interactions`), Regimen
  (`/polypharmacy`), Network and drug stories (`/graph`), Model (`/evaluation`).
- `src/components/` -- the layout, the network stage and its labels, variant picker, drug
  search, the score ladder, 2D/3D structure & motif viewers, charts and notices.
- `src/network/` -- the drug network model, V2000 3D molblock parser, the layout for each
  view, and `scene/` with the three.js renderer. The scene loads separately, so pages render
  before it arrives.
- `src/state/` -- the shared network, selected model variant, what the stage shows, and
  recent checks kept in `localStorage`.
- `src/styles/` -- design tokens and one style sheet per part of the UI.
- `src/services/api.ts` -- typed fetch wrapper for every backend endpoint.
- `src/types/api.ts` -- TypeScript types mirroring the backend's Pydantic schemas.
