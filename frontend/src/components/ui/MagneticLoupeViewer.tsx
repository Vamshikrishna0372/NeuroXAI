import React, { useCallback, useRef, useState } from "react";
import { Search } from "lucide-react";

interface MagneticLoupeViewerProps {
  imageUrl: string;
  alt: string;
  zoom?: number;
  lensSize?: number;
  className?: string;
  aspectClassName?: string;
  overlayBadge?: React.ReactNode;
}

interface PointerState {
  active: boolean;
  normX: number;
  normY: number;
  pixelX: number;
  pixelY: number;
  boxWidth: number;
  boxHeight: number;
}

export function MagneticLoupeViewer({
  imageUrl,
  alt,
  zoom = 2.5,
  lensSize = 136,
  className = "",
  aspectClassName = "aspect-square",
  overlayBadge,
}: MagneticLoupeViewerProps) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [loupeEnabled, setLoupeEnabled] = useState(true);
  const [pointer, setPointer] = useState<PointerState>({
    active: false,
    normX: 0.5,
    normY: 0.5,
    pixelX: 112,
    pixelY: 112,
    boxWidth: 224,
    boxHeight: 224,
  });

  const updatePointer = useCallback((clientX: number, clientY: number) => {
    if (!frameRef.current) return;
    const rect = frameRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const normX = Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1);
    const normY = Math.min(Math.max((clientY - rect.top) / rect.height, 0), 1);
    setPointer({
      active: true,
      normX,
      normY,
      pixelX: Math.round(normX * 224),
      pixelY: Math.round(normY * 224),
      boxWidth: rect.width,
      boxHeight: rect.height,
    });
  }, []);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!loupeEnabled) return;
    updatePointer(e.clientX, e.clientY);
  };

  const handleTouchMove = (e: React.TouchEvent<HTMLDivElement>) => {
    if (!loupeEnabled || e.touches.length === 0) return;
    updatePointer(e.touches[0].clientX, e.touches[0].clientY);
  };

  const handleLeave = () => {
    setPointer((prev) => ({ ...prev, active: false }));
  };

  const halfLens = lensSize / 2;
  const lensLeft = pointer.normX * pointer.boxWidth - halfLens;
  const lensTop = pointer.normY * pointer.boxHeight - halfLens;
  const bgPosX = -(pointer.normX * pointer.boxWidth * zoom - halfLens);
  const bgPosY = -(pointer.normY * pointer.boxHeight * zoom - halfLens);

  return (
    <div className={`flex flex-col gap-2 ${className}`}>
      <div
        ref={frameRef}
        onPointerEnter={handlePointerMove}
        onPointerMove={handlePointerMove}
        onPointerLeave={handleLeave}
        onTouchStart={handleTouchMove}
        onTouchMove={handleTouchMove}
        onTouchEnd={handleLeave}
        className={`relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 select-none ${aspectClassName} ${
          loupeEnabled ? "cursor-crosshair" : "cursor-default"
        }`}
      >
        <img
          src={imageUrl}
          alt={alt}
          draggable={false}
          className="h-full w-full object-contain"
        />

        {overlayBadge && (
          <div className="pointer-events-none absolute top-2.5 left-2.5 z-10">
            {overlayBadge}
          </div>
        )}

        {loupeEnabled && pointer.active && (
          <div
            aria-hidden="true"
            style={{
              width: `${lensSize}px`,
              height: `${lensSize}px`,
              left: `${lensLeft}px`,
              top: `${lensTop}px`,
              backgroundImage: `url("${imageUrl}")`,
              backgroundRepeat: "no-repeat",
              backgroundSize: `${pointer.boxWidth * zoom}px ${pointer.boxHeight * zoom}px`,
              backgroundPosition: `${bgPosX}px ${bgPosY}px`,
            }}
            className="pointer-events-none absolute z-20 rounded-full border-2 border-[#2DD4BF] bg-slate-950 shadow-lg ring-2 ring-slate-900/60"
          >
            {/* Precision Crosshair Reticle */}
            <div className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-[#2DD4BF]/65" />
            <div className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-[#2DD4BF]/65" />
            <div className="absolute top-1/2 left-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-[#2DD4BF] bg-slate-950/60" />
          </div>
        )}

        {/* Live Coordinate Telemetry Pill */}
        <div className="pointer-events-none absolute right-2.5 bottom-2.5 z-20 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-1 font-mono-telemetry text-[11px] text-slate-100">
          {loupeEnabled && pointer.active
            ? `X:${String(pointer.pixelX).padStart(3, "0")} Y:${String(pointer.pixelY).padStart(3, "0")} • ${zoom.toFixed(1)}×`
            : `224×224 • ${zoom.toFixed(1)}× Loupe`}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2">
        <span className="font-mono-telemetry text-xs text-slate-600">
          {loupeEnabled
            ? "Hover or touch-drag across scan for optical inspection"
            : "Optical loupe paused"}
        </span>
        <button
          type="button"
          onClick={() => setLoupeEnabled((prev) => !prev)}
          aria-pressed={loupeEnabled}
          className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <Search className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
          <span>{loupeEnabled ? "Loupe Active" : "Enable Loupe"}</span>
        </button>
      </div>
    </div>
  );
}
