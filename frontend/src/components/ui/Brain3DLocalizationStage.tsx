import React, { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "framer-motion";
import { Compass, Layers, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import * as THREE from "three";

type SlicePlaneAxis = "axial" | "coronal";

interface Brain3DLocalizationStageProps {
  primaryQuadrant?: string | null;
  hotspotCoveragePct?: number | null;
  predictedClass?: string | null;
  mode?: "telemetry" | "ambient";
  heightPx?: number;
  className?: string;
}

function resolveQuadrantPosition(quadrant?: string | null): [number, number, number] {
  const q = (quadrant || "").toLowerCase();
  if (!q || q.includes("central") || q.includes("sellar")) {
    return [0.0, -0.08, 0.08];
  }
  const x = q.includes("left") ? -0.48 : 0.48;
  const z = q.includes("frontal") || q.includes("anterior") ? 0.56 : -0.56;
  const y = q.includes("frontal") ? 0.2 : 0.14;
  return [x, y, z];
}

function resolveSeverityHex(predictedClass?: string | null): number {
  const cls = (predictedClass || "").trim().toLowerCase();
  if (cls === "glioma") return 0xf43f5e;
  if (cls === "meningioma") return 0xf59e0b;
  if (cls === "pituitary") return 0x38bdf8;
  if (cls === "no-tumor" || cls === "notumor") return 0x10b981;
  return 0x2dd4bf;
}

function resolveSeverityBadgeStyle(predictedClass?: string | null): string {
  const cls = (predictedClass || "").trim().toLowerCase();
  if (cls === "glioma") return "text-rose-300 border-rose-500/40 bg-rose-950/60";
  if (cls === "meningioma") return "text-amber-300 border-amber-500/40 bg-amber-950/60";
  if (cls === "pituitary") return "text-sky-300 border-sky-500/40 bg-sky-950/60";
  return "text-[#2DD4BF] border-teal-500/40 bg-teal-950/60";
}

export function Brain3DLocalizationStage({
  primaryQuadrant = "Central / Sellar Midline",
  hotspotCoveragePct = 14.0,
  predictedClass = "Glioma",
  mode = "telemetry",
  heightPx = 240,
  className = "",
}: Brain3DLocalizationStageProps) {
  const prefersReducedMotion = useReducedMotion();
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [webglFailed, setWebglFailed] = useState(false);
  const [slicePlane, setSlicePlane] = useState<SlicePlaneAxis>("axial");
  const [sliceOffsetMm, setSliceOffsetMm] = useState<number>(0);

  const slicePlaneRef = useRef<SlicePlaneAxis>("axial");
  const sliceOffsetRef = useRef<number>(0);
  const rotationRef = useRef<{ x: number; y: number }>({ x: 0.28, y: -0.45 });
  const zoomRef = useRef<number>(3.65);
  const draggingRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
  });

  useEffect(() => {
    slicePlaneRef.current = slicePlane;
  }, [slicePlane]);

  useEffect(() => {
    sliceOffsetRef.current = sliceOffsetMm;
  }, [sliceOffsetMm]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    const width = Math.max(container.clientWidth, 240);
    const height = Math.max(container.clientHeight, heightPx);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 50);
    camera.position.set(0, 0.2, zoomRef.current);

    // Clinical ambient + directional rim lighting
    const ambientLight = new THREE.AmbientLight(0xe2e8f0, 0.9);
    scene.add(ambientLight);

    const keyLight = new THREE.DirectionalLight(0x2dd4bf, 1.35);
    keyLight.position.set(3, 4, 4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.9);
    rimLight.position.set(-4, -2, -3);
    scene.add(rimLight);

    const brainGroup = new THREE.Group();
    scene.add(brainGroup);

    // Sculpted Left & Right Cortical Hemispheres
    const lobeGeo = new THREE.SphereGeometry(0.92, 26, 18);
    lobeGeo.scale(0.76, 0.88, 1.18);

    const cortexMat = new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.14,
      roughness: 0.25,
      metalness: 0.05,
      depthWrite: false,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x0d9488,
      wireframe: true,
      transparent: true,
      opacity: 0.2,
    });

    const leftLobe = new THREE.Mesh(lobeGeo, cortexMat);
    leftLobe.position.set(-0.46, 0, 0);
    const leftWire = new THREE.Mesh(lobeGeo, wireMat);
    leftWire.position.set(-0.46, 0, 0);

    const rightLobe = new THREE.Mesh(lobeGeo, cortexMat);
    rightLobe.position.set(0.46, 0, 0);
    const rightWire = new THREE.Mesh(lobeGeo, wireMat);
    rightWire.position.set(0.46, 0, 0);

    brainGroup.add(leftLobe, leftWire, rightLobe, rightWire);

    // Neural Point Cloud along cortical shell
    const posAttr = lobeGeo.attributes.position;
    const nodePositions: number[] = [];
    for (let i = 0; i < posAttr.count; i += 2) {
      const vx = posAttr.getX(i);
      const vy = posAttr.getY(i);
      const vz = posAttr.getZ(i);
      nodePositions.push(vx - 0.46, vy, vz);
      nodePositions.push(vx + 0.46, vy, vz);
    }
    const pointGeo = new THREE.BufferGeometry();
    pointGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(nodePositions, 3)
    );
    const pointMat = new THREE.PointsMaterial({
      color: 0x2dd4bf,
      size: 0.032,
      transparent: true,
      opacity: 0.72,
    });
    const neuralCloud = new THREE.Points(pointGeo, pointMat);
    brainGroup.add(neuralCloud);

    // Axial Stereotactic Reference Ring
    const ringGeo = new THREE.RingGeometry(1.38, 1.40, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x334155,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
    });
    const axialRing = new THREE.Mesh(ringGeo, ringMat);
    axialRing.rotation.x = Math.PI / 2;
    axialRing.position.y = -0.78;
    brainGroup.add(axialRing);

    // Interactive Translucent Axial / Coronal Slice-Plane Scrubber Mesh
    const slicePlaneGeo = new THREE.PlaneGeometry(2.35, 2.55);
    const slicePlaneMat = new THREE.MeshBasicMaterial({
      color: 0x2dd4bf,
      transparent: true,
      opacity: 0.18,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const slicePlaneMesh = new THREE.Mesh(slicePlaneGeo, slicePlaneMat);

    const sliceEdgeGeo = new THREE.EdgesGeometry(slicePlaneGeo);
    const sliceEdgeMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.85,
    });
    const sliceEdgeLines = new THREE.LineSegments(sliceEdgeGeo, sliceEdgeMat);
    slicePlaneMesh.add(sliceEdgeLines);
    brainGroup.add(slicePlaneMesh);

    // Grad-CAM Tumor Beacon mapped to primaryQuadrant
    const [bx, by, bz] = resolveQuadrantPosition(primaryQuadrant);
    const beaconColor = resolveSeverityHex(predictedClass);
    const clampedCov = Math.min(Math.max(Number(hotspotCoveragePct ?? 12), 1), 65);
    const coreRadius = 0.13 + (clampedCov / 65) * 0.15;

    const coreGeo = new THREE.SphereGeometry(coreRadius, 20, 16);
    const coreMat = new THREE.MeshBasicMaterial({
      color: beaconColor,
      transparent: true,
      opacity: 0.92,
    });
    const beaconCore = new THREE.Mesh(coreGeo, coreMat);
    beaconCore.position.set(bx, by, bz);

    const haloGeo = new THREE.SphereGeometry(coreRadius * 1.85, 20, 16);
    const haloMat = new THREE.MeshBasicMaterial({
      color: beaconColor,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    const beaconHalo = new THREE.Mesh(haloGeo, haloMat);
    beaconHalo.position.set(bx, by, bz);

    brainGroup.add(beaconCore, beaconHalo);

    const resizeObserver = new ResizeObserver(() => {
      if (!container || !renderer) return;
      const w = Math.max(container.clientWidth, 240);
      const h = Math.max(container.clientHeight, heightPx);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const startMs = performance.now();

    const animate = () => {
      const elapsed = (performance.now() - startMs) * 0.001;

      if (!prefersReducedMotion && !draggingRef.current.active) {
        rotationRef.current.y += 0.0032;
      }

      brainGroup.rotation.x = rotationRef.current.x;
      brainGroup.rotation.y = rotationRef.current.y;
      camera.position.z += (zoomRef.current - camera.position.z) * 0.14;

      const normSlice = sliceOffsetRef.current / 45.0;
      if (slicePlaneRef.current === "axial") {
        slicePlaneMesh.rotation.set(Math.PI / 2, 0, 0);
        slicePlaneMesh.position.set(0, normSlice * 0.82, 0);
      } else {
        slicePlaneMesh.rotation.set(0, 0, 0);
        slicePlaneMesh.position.set(0, 0, normSlice * 0.96);
      }

      if (!prefersReducedMotion) {
        const pulse = 1 + Math.sin(elapsed * 3.1) * 0.18;
        beaconHalo.scale.set(pulse, pulse, pulse);
        haloMat.opacity = 0.20 + (Math.sin(elapsed * 3.1) + 1) * 0.09;
      }

      renderer?.render(scene, camera);
      rafId = window.requestAnimationFrame(animate);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      lobeGeo.dispose();
      cortexMat.dispose();
      wireMat.dispose();
      pointGeo.dispose();
      pointMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      slicePlaneGeo.dispose();
      slicePlaneMat.dispose();
      sliceEdgeGeo.dispose();
      sliceEdgeMat.dispose();
      coreGeo.dispose();
      coreMat.dispose();
      haloGeo.dispose();
      haloMat.dispose();
      renderer?.dispose();
      if (renderer?.domElement && renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [primaryQuadrant, hotspotCoveragePct, predictedClass, heightPx, prefersReducedMotion]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current.active) return;
    const dx = e.clientX - draggingRef.current.lastX;
    const dy = e.clientY - draggingRef.current.lastY;
    draggingRef.current.lastX = e.clientX;
    draggingRef.current.lastY = e.clientY;
    rotationRef.current.y += dx * 0.009;
    rotationRef.current.x = Math.min(Math.max(rotationRef.current.x + dy * 0.009, -1.1), 1.1);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingRef.current.active) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      draggingRef.current.active = false;
    }
  };

  const handleResetView = () => {
    rotationRef.current = { x: 0.28, y: -0.45 };
    zoomRef.current = 3.65;
  };

  const handleZoom = (delta: number) => {
    zoomRef.current = Math.min(Math.max(zoomRef.current + delta, 2.3), 5.2);
  };

  const [bx, , bz] = resolveQuadrantPosition(primaryQuadrant);
  const svgCx = 120 + bx * 55;
  const svgCy = 70 - bz * 45;

  const formattedDepth = `${sliceOffsetMm >= 0 ? "+" : ""}${sliceOffsetMm}mm`;

  return (
    <div
      className={`overflow-hidden rounded-xl border border-slate-200 bg-slate-950 ${className}`}
    >
      <div className="relative" style={{ height: `${heightPx}px` }}>
        {webglFailed ? (
          /* Static Accessible SVG Fallback when WebGL is disabled */
          <div className="flex h-full w-full items-center justify-center p-4">
            <svg
              viewBox="0 0 240 140"
              className="h-full w-full max-w-[260px]"
              role="img"
              aria-label={`3D hemisphere localization fallback: ${primaryQuadrant}`}
            >
              <ellipse
                cx="94"
                cy="70"
                rx="38"
                ry="52"
                fill="rgba(56,189,248,0.12)"
                stroke="#0D9488"
                strokeWidth="1.5"
              />
              <ellipse
                cx="146"
                cy="70"
                rx="38"
                ry="52"
                fill="rgba(56,189,248,0.12)"
                stroke="#0D9488"
                strokeWidth="1.5"
              />
              <line
                x1="36"
                y1={70 - (sliceOffsetMm / 45) * 42}
                x2="204"
                y2={70 - (sliceOffsetMm / 45) * 42}
                stroke="#38BDF8"
                strokeDasharray="4 3"
                strokeWidth="1.3"
              />
              <circle cx={svgCx} cy={svgCy} r="14" fill="rgba(244,63,94,0.28)" />
              <circle cx={svgCx} cy={svgCy} r="6" fill="#2DD4BF" />
            </svg>
          </div>
        ) : (
          <div
            ref={mountRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            aria-label="Interactive 3D Brain Hemisphere Localization Stage — drag to orbit"
            className="h-full w-full cursor-grab active:cursor-grabbing touch-none"
          />
        )}

        {/* Top-Left Telemetry Overlay */}
        <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-col gap-1">
          <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-1 font-mono-telemetry text-[11px] font-semibold text-slate-100">
            <Compass className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
            <span>{mode === "ambient" ? "3D CORTICAL ATLAS" : "3D GRAD-CAM BEACON"}</span>
          </span>
          {primaryQuadrant && (
            <span
              className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold ${resolveSeverityBadgeStyle(
                predictedClass
              )}`}
            >
              {primaryQuadrant}
            </span>
          )}
        </div>

        {/* Top-Right Orbit & Zoom Controls (>= 44px touch targets) */}
        <div className="absolute top-2 right-2 flex items-center gap-1">
          <button
            type="button"
            onClick={() => handleZoom(-0.45)}
            aria-label="Zoom in 3D brain stage"
            className="flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-slate-700 bg-slate-900/85 text-slate-100 transition-colors hover:border-[#2DD4BF] hover:text-[#2DD4BF] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
          >
            <ZoomIn className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => handleZoom(0.45)}
            aria-label="Zoom out 3D brain stage"
            className="flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-slate-700 bg-slate-900/85 text-slate-100 transition-colors hover:border-[#2DD4BF] hover:text-[#2DD4BF] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
          >
            <ZoomOut className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => {
              handleResetView();
              setSliceOffsetMm(0);
              setSlicePlane("axial");
            }}
            aria-label="Reset 3D brain camera view"
            className="flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-slate-700 bg-slate-900/85 text-slate-100 transition-colors hover:border-[#2DD4BF] hover:text-[#2DD4BF] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
          >
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="pointer-events-none absolute bottom-2 left-2.5 rounded-md border border-slate-700/80 bg-slate-900/85 px-2 py-0.5 font-mono-telemetry text-[10px] text-[#2DD4BF]">
          {slicePlane.toUpperCase()} {formattedDepth}
          {hotspotCoveragePct != null ? ` • COV ${hotspotCoveragePct.toFixed(1)}%` : ""}
        </div>
      </div>

      {/* Interactive Axial / Coronal Slice-Plane Scrubber Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/95 px-2.5 py-1">
        <div className="flex items-center gap-1.5">
          <Layers className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
          {(["axial", "coronal"] as const).map((axis) => (
            <button
              key={axis}
              type="button"
              onClick={() => setSlicePlane(axis)}
              aria-pressed={slicePlane === axis}
              className={`min-h-[44px] cursor-pointer rounded-lg border px-2.5 font-mono-telemetry text-[11px] font-semibold uppercase transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                slicePlane === axis
                  ? "border-[#2DD4BF] bg-[#0F766E] text-white"
                  : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
              }`}
            >
              {axis}
            </button>
          ))}
        </div>

        <div className="flex min-w-[170px] flex-1 items-center gap-2 sm:max-w-xs">
          <label
            htmlFor="brain-3d-slice-scrubber"
            className="shrink-0 font-mono-telemetry text-[11px] font-medium text-slate-200"
          >
            Slice
          </label>
          <input
            id="brain-3d-slice-scrubber"
            type="range"
            min={-45}
            max={45}
            step={1}
            value={sliceOffsetMm}
            onChange={(e) => setSliceOffsetMm(Number(e.target.value))}
            aria-label="3D volumetric slice-plane depth scrubber (-45mm to +45mm)"
            className="nx-range nx-range-dark w-full"
          />
          <span className="w-12 shrink-0 text-right font-mono-telemetry text-[11px] font-bold text-[#2DD4BF]">
            {formattedDepth}
          </span>
        </div>
      </div>
    </div>
  );
}
