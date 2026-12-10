import React, { useRef, useState } from "react";
import {
  motion,
  useMotionTemplate,
  useMotionValue,
  useReducedMotion,
  useSpring,
  useTransform,
} from "framer-motion";

interface SpatialTiltStageProps {
  children: React.ReactNode;
  className?: string;
  maxTiltDeg?: number;
  disabled?: boolean;
}

export function SpatialTiltStage({
  children,
  className = "",
  maxTiltDeg = 5,
  disabled = false,
}: SpatialTiltStageProps) {
  const prefersReducedMotion = useReducedMotion();
  const isStatic = Boolean(prefersReducedMotion || disabled);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isHovered, setIsHovered] = useState(false);

  const rawX = useMotionValue(0);
  const rawY = useMotionValue(0);
  const sheenPctX = useMotionValue(50);
  const sheenPctY = useMotionValue(50);

  const springConfig = { stiffness: 220, damping: 26, mass: 0.6 };
  const smoothX = useSpring(rawX, springConfig);
  const smoothY = useSpring(rawY, springConfig);

  const rotateX = useTransform(smoothY, [-0.5, 0.5], [maxTiltDeg, -maxTiltDeg]);
  const rotateY = useTransform(smoothX, [-0.5, 0.5], [-maxTiltDeg, maxTiltDeg]);

  const sheenBackground = useMotionTemplate`radial-gradient(380px circle at ${sheenPctX}% ${sheenPctY}%, rgba(13, 148, 136, 0.10), rgba(2, 132, 199, 0.04) 45%, transparent 75%)`;

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isStatic || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    const px = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1);
    const py = Math.min(Math.max((e.clientY - rect.top) / rect.height, 0), 1);

    rawX.set(px - 0.5);
    rawY.set(py - 0.5);
    sheenPctX.set(px * 100);
    sheenPctY.set(py * 100);
  };

  const handlePointerLeave = () => {
    setIsHovered(false);
    rawX.set(0);
    rawY.set(0);
    sheenPctX.set(50);
    sheenPctY.set(50);
  };

  if (isStatic) {
    return <div className={`relative ${className}`}>{children}</div>;
  }

  return (
    <div style={{ perspective: "1100px" }} className="relative">
      <motion.div
        ref={containerRef}
        onPointerEnter={() => setIsHovered(true)}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        style={{
          rotateX,
          rotateY,
          transformStyle: "preserve-3d",
        }}
        className={`relative transform-gpu will-change-transform ${className}`}
      >
        <motion.div
          aria-hidden="true"
          style={{ background: sheenBackground }}
          animate={{ opacity: isHovered ? 1 : 0 }}
          transition={{ duration: 0.2 }}
          className="pointer-events-none absolute inset-0 z-10 rounded-[inherit]"
        />
        {children}
      </motion.div>
    </div>
  );
}
