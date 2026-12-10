import React, { useRef, useState } from "react";
import {
  motion,
  useMotionTemplate,
  useMotionValue,
  useReducedMotion,
  useSpring,
  useTransform,
} from "framer-motion";

interface TiltCardProps {
  children: React.ReactNode;
  className?: string;
  maxTiltDeg?: number;
  disabled?: boolean;
}

export function TiltCard({
  children,
  className = "",
  maxTiltDeg = 4.5,
  disabled = false,
}: TiltCardProps) {
  const prefersReducedMotion = useReducedMotion();
  const isStatic = Boolean(prefersReducedMotion || disabled);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const [hovered, setHovered] = useState(false);

  const rawX = useMotionValue(0);
  const rawY = useMotionValue(0);
  const sheenX = useMotionValue(50);
  const sheenY = useMotionValue(50);

  const springCfg = { stiffness: 240, damping: 24, mass: 0.55 };
  const smoothX = useSpring(rawX, springCfg);
  const smoothY = useSpring(rawY, springCfg);

  const rotateX = useTransform(smoothY, [-0.5, 0.5], [maxTiltDeg, -maxTiltDeg]);
  const rotateY = useTransform(smoothX, [-0.5, 0.5], [-maxTiltDeg, maxTiltDeg]);
  const sheenBg = useMotionTemplate`radial-gradient(280px circle at ${sheenX}% ${sheenY}%, rgba(13, 148, 136, 0.12), rgba(2, 132, 199, 0.05) 48%, transparent 78%)`;

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isStatic || !cardRef.current) return;
    const rect = cardRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const px = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1);
    const py = Math.min(Math.max((e.clientY - rect.top) / rect.height, 0), 1);

    rawX.set(px - 0.5);
    rawY.set(py - 0.5);
    sheenX.set(px * 100);
    sheenY.set(py * 100);
  };

  const handlePointerLeave = () => {
    setHovered(false);
    rawX.set(0);
    rawY.set(0);
    sheenX.set(50);
    sheenY.set(50);
  };

  if (isStatic) {
    return <div className={`relative ${className}`}>{children}</div>;
  }

  return (
    <div style={{ perspective: "1000px" }} className="relative">
      <motion.div
        ref={cardRef}
        onPointerEnter={() => setHovered(true)}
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
          style={{ background: sheenBg }}
          animate={{ opacity: hovered ? 1 : 0 }}
          transition={{ duration: 0.18 }}
          className="pointer-events-none absolute inset-0 z-10 rounded-[inherit]"
        />
        {children}
      </motion.div>
    </div>
  );
}
