import { useEffect, useMemo, useRef, useState } from "react";
import { useMediaQuery } from "../hooks/useMediaQuery";
import { parseMolBlock } from "../network/molblock";

interface MoleculeViewer3DProps {
  title: string;
  molblock: string | null | undefined;
  highlightAtoms?: number[];
  height?: number;
}

const ELEMENT_COLORS: Record<string, number> = {
  C: 0x4d6265,
  N: 0x2563eb,
  O: 0xd94645,
  S: 0xd99b26,
  P: 0xe67e22,
  F: 0x10b981,
  Cl: 0x059669,
  Br: 0x991b1b,
  I: 0x7c3aed,
  H: 0xd6e0e1,
};

const HIGHLIGHT_COLOR = 0xc22b8d;

export function MoleculeViewer3D({
  title,
  molblock,
  highlightAtoms = [],
  height = 240,
}: MoleculeViewer3DProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const parsed = useMemo(() => parseMolBlock(molblock), [molblock]);
  const [failed, setFailed] = useState(false);
  const [showHighlights, setShowHighlights] = useState(true);
  const reducedMotion = useMediaQuery("(prefers-reduced-motion: reduce)");

  const highlightSet = useMemo(
    () => new Set(showHighlights ? highlightAtoms : []),
    [highlightAtoms, showHighlights],
  );

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !parsed) return;

    let cancelled = false;
    let cleanup = () => {};

    import("three")
      .then((THREE) => {
        if (cancelled) return;

        let renderer: InstanceType<typeof THREE.WebGLRenderer>;
        try {
          renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        } catch {
          setFailed(true);
          return;
        }

        const width = Math.max(host.clientWidth, 240);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(width, height);
        host.innerHTML = "";
        host.appendChild(renderer.domElement);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 200);
        camera.position.set(0, 0, Math.max(parsed.radius * 2.55, 5.5));

        const ambient = new THREE.AmbientLight(0xffffff, 0.8);
        const keyLight = new THREE.DirectionalLight(0xffffff, 0.9);
        keyLight.position.set(6, 8, 10);
        const fillLight = new THREE.DirectionalLight(0xa8e5dc, 0.4);
        fillLight.position.set(-6, -4, 5);
        scene.add(ambient, keyLight, fillLight);

        const group = new THREE.Group();
        scene.add(group);

        const disposables: { dispose: () => void }[] = [];
        const atomGeo = new THREE.SphereGeometry(0.32, 20, 16);
        const highlightGeo = new THREE.SphereGeometry(0.42, 22, 18);
        const bondGeo = new THREE.CylinderGeometry(0.11, 0.11, 1, 12);
        disposables.push(atomGeo, highlightGeo, bondGeo);

        const materialCache = new Map<string, InstanceType<typeof THREE.MeshStandardMaterial>>();
        const matFor = (color: number, emissive = 0x000000) => {
          const key = `${color}-${emissive}`;
          let mat = materialCache.get(key);
          if (!mat) {
            mat = new THREE.MeshStandardMaterial({
              color,
              emissive,
              roughness: 0.38,
              metalness: 0.08,
            });
            materialCache.set(key, mat);
            disposables.push(mat);
          }
          return mat;
        };

        const up = new THREE.Vector3(0, 1, 0);
        for (const atom of parsed.atoms) {
          const isHl = highlightSet.has(atom.index);
          const color = isHl ? HIGHLIGHT_COLOR : (ELEMENT_COLORS[atom.element] ?? 0x63797c);
          const mesh = new THREE.Mesh(
            isHl ? highlightGeo : atomGeo,
            matFor(color, isHl ? 0x3b0b29 : 0x000000),
          );
          mesh.position.set(atom.x, atom.y, atom.z);
          group.add(mesh);
        }

        const bondColor = matFor(0xb9c8ca);
        const hlBondColor = matFor(0xe36cb0, 0x2a071d);
        for (const bond of parsed.bonds) {
          const a = parsed.atoms[bond.a];
          const b = parsed.atoms[bond.b];
          const va = new THREE.Vector3(a.x, a.y, a.z);
          const vb = new THREE.Vector3(b.x, b.y, b.z);
          const delta = vb.clone().sub(va);
          const len = delta.length();
          if (len < 1e-4) continue;
          const isHl = highlightSet.has(bond.a) && highlightSet.has(bond.b);
          const mesh = new THREE.Mesh(bondGeo, isHl ? hlBondColor : bondColor);
          mesh.position.copy(va).addScaledVector(delta, 0.5);
          mesh.scale.set(1, len, 1);
          mesh.quaternion.setFromUnitVectors(up, delta.normalize());
          group.add(mesh);
        }

        let dragging = false;
        let lastX = 0;
        let lastY = 0;
        let spin = !reducedMotion;
        let rafId = 0;

        const canvas = renderer.domElement;
        const onPointerDown = (e: PointerEvent) => {
          dragging = true;
          spin = false;
          lastX = e.clientX;
          lastY = e.clientY;
          canvas.setPointerCapture(e.pointerId);
        };
        const onPointerMove = (e: PointerEvent) => {
          if (!dragging) return;
          group.rotation.y += (e.clientX - lastX) * 0.012;
          group.rotation.x += (e.clientY - lastY) * 0.012;
          lastX = e.clientX;
          lastY = e.clientY;
        };
        const onPointerUp = (e: PointerEvent) => {
          dragging = false;
          if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        };
        const onWheel = (e: WheelEvent) => {
          e.preventDefault();
          const nextZ = camera.position.z + e.deltaY * 0.01;
          camera.position.z = Math.min(Math.max(nextZ, 3.2), parsed.radius * 5 + 6);
        };

        canvas.addEventListener("pointerdown", onPointerDown);
        canvas.addEventListener("pointermove", onPointerMove);
        canvas.addEventListener("pointerup", onPointerUp);
        canvas.addEventListener("wheel", onWheel, { passive: false });

        const observer = new ResizeObserver(() => {
          const w = Math.max(host.clientWidth, 220);
          camera.aspect = w / height;
          camera.updateProjectionMatrix();
          renderer.setSize(w, height);
        });
        observer.observe(host);

        const renderLoop = () => {
          if (spin && !dragging) group.rotation.y += 0.004;
          renderer.render(scene, camera);
          rafId = window.requestAnimationFrame(renderLoop);
        };
        renderLoop();

        cleanup = () => {
          window.cancelAnimationFrame(rafId);
          observer.disconnect();
          canvas.removeEventListener("pointerdown", onPointerDown);
          canvas.removeEventListener("pointermove", onPointerMove);
          canvas.removeEventListener("pointerup", onPointerUp);
          canvas.removeEventListener("wheel", onWheel);
          for (const item of disposables) item.dispose();
          renderer.dispose();
          host.innerHTML = "";
        };
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });

    return () => {
      cancelled = true;
      cleanup();
    };
  }, [parsed, height, highlightSet, reducedMotion]);

  if (!parsed) {
    return (
      <div className="mol-card mol-card--empty">
        <strong>{title}</strong>
        <p>3D conformer unavailable for this entry.</p>
      </div>
    );
  }

  if (failed) {
    return (
      <div className="mol-card mol-card--empty">
        <strong>{title}</strong>
        <p>3D conformer needs WebGL, which is unavailable in this browser.</p>
      </div>
    );
  }

  return (
    <div className="mol-card">
      <div className="mol-card__head">
        <strong>{title}</strong>
        <span className="mol-card__hint">Drag to rotate · scroll to zoom</span>
      </div>
      <div
        ref={hostRef}
        className="mol-card__canvas"
        style={{ height }}
        role="img"
        aria-label={`Interactive 3D conformer of ${title}`}
      />
      {highlightAtoms.length > 0 && (
        <label className="mol-card__toggle">
          <input
            type="checkbox"
            checked={showHighlights}
            onChange={(e) => setShowHighlights(e.target.checked)}
          />
          <span>Highlight {highlightAtoms.length} shared-motif atoms</span>
        </label>
      )}
    </div>
  );
}
