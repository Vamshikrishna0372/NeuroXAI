export type MriPhantomPresetId = "glioma" | "meningioma" | "pituitary" | "notumor";

export interface MriPhantomPreset {
  id: MriPhantomPresetId;
  title: string;
  subtitle: string;
  scanCode: string;
  patientLabel: string;
  teslaStrength: "1.5T" | "3.0T";
  filename: string;
  badgeText: string;
}

export const MRI_CALIBRATION_PHANTOMS: MriPhantomPreset[] = [
  {
    id: "glioma",
    title: "Glioma Phantom",
    subtitle: "Left frontal ring-enhancing mass + perilesional edema",
    scanCode: "PHM-GLI-01",
    patientLabel: "CALIBRATION-GLIOMA",
    teslaStrength: "3.0T",
    filename: "phantom_glioma_t1c.png",
    badgeText: "GLI",
  },
  {
    id: "meningioma",
    title: "Meningioma Phantom",
    subtitle: "Right parietal extra-axial dural-based hyperintensity",
    scanCode: "PHM-MEN-02",
    patientLabel: "CALIBRATION-MENINGIOMA",
    teslaStrength: "3.0T",
    filename: "phantom_meningioma_t1c.png",
    badgeText: "MEN",
  },
  {
    id: "pituitary",
    title: "Pituitary Phantom",
    subtitle: "Central sellar / suprasellar enhancing lesion",
    scanCode: "PHM-PIT-03",
    patientLabel: "CALIBRATION-PITUITARY",
    teslaStrength: "1.5T",
    filename: "phantom_pituitary_t1c.png",
    badgeText: "PIT",
  },
  {
    id: "notumor",
    title: "Healthy Cortex Phantom",
    subtitle: "Symmetric lateral ventricles & normal cortical parenchyma",
    scanCode: "PHM-NRM-04",
    patientLabel: "CALIBRATION-NORMAL",
    teslaStrength: "3.0T",
    filename: "phantom_healthy_t1.png",
    badgeText: "NRM",
  },
];

function deterministicNoise(x: number, y: number, seed: number): number {
  const n = Math.sin(x * 12.9898 + y * 78.233 + seed * 37.719) * 43758.5453;
  return n - Math.floor(n);
}

/**
 * Generate a 256x256 synthetic axial T1-post-contrast brain MRI PNG File
 * using an offscreen HTML5 canvas so calibration runs hit the real /api/analyze pipeline.
 */
export async function generateMriPhantomFile(
  preset: MriPhantomPreset
): Promise<File> {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D canvas context unavailable for MRI phantom synthesis.");
  }

  // Dark MRI background
  ctx.fillStyle = "#080A0E";
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;

  // Outer cranium & scalp silhouette
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(0.88, 1.04);

  // Outer cortical skull table
  const skullGrad = ctx.createRadialGradient(0, -4, 62, 0, 0, 108);
  skullGrad.addColorStop(0.0, "#1E242D");
  skullGrad.addColorStop(0.86, "#2A303A");
  skullGrad.addColorStop(0.92, "#9AA6B8");
  skullGrad.addColorStop(0.97, "#3B4252");
  skullGrad.addColorStop(1.0, "#080A0E");
  ctx.fillStyle = skullGrad;
  ctx.beginPath();
  ctx.arc(0, 0, 108, 0, Math.PI * 2);
  ctx.fill();

  // Inner parenchyma (white + grey matter base)
  const brainGrad = ctx.createRadialGradient(0, 0, 12, 0, 0, 92);
  brainGrad.addColorStop(0.0, "#6E7785");
  brainGrad.addColorStop(0.55, "#838D9D");
  brainGrad.addColorStop(0.85, "#606875");
  brainGrad.addColorStop(1.0, "#232933");
  ctx.fillStyle = brainGrad;
  ctx.beginPath();
  ctx.arc(0, 0, 92, 0, Math.PI * 2);
  ctx.fill();

  // Subtle sulcal folds & cortical gyri
  ctx.strokeStyle = "rgba(24, 28, 36, 0.45)";
  ctx.lineWidth = 2.1;
  for (let angle = 0; angle < Math.PI * 2; angle += Math.PI / 9) {
    const rStart = 64 + Math.sin(angle * 3) * 6;
    const rEnd = 89;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * rStart, Math.sin(angle) * rStart);
    ctx.quadraticCurveTo(
      Math.cos(angle + 0.14) * ((rStart + rEnd) / 2),
      Math.sin(angle + 0.14) * ((rStart + rEnd) / 2),
      Math.cos(angle + 0.04) * rEnd,
      Math.sin(angle + 0.04) * rEnd
    );
    ctx.stroke();
  }

  // Falx cerebri midline
  ctx.strokeStyle = "rgba(20, 24, 30, 0.65)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(0, -88);
  ctx.lineTo(0, 88);
  ctx.stroke();

  // Lateral ventricles (butterfly dark CSF cavities)
  ctx.fillStyle = "#171B22";
  ctx.beginPath();
  ctx.ellipse(-10, -4, 7, 22, -0.25, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(10, -4, 7, 22, 0.25, 0, Math.PI * 2);
  ctx.fill();

  // Phantom-specific anatomical pathology
  if (preset.id === "glioma") {
    // Left Frontal Ring-Enhancing Mass + Perilesional Edema (radiologic left = viewer right or left lobe)
    const lx = -34;
    const ly = -32;
    const edema = ctx.createRadialGradient(lx, ly, 8, lx, ly, 34);
    edema.addColorStop(0.0, "rgba(70, 78, 90, 0.85)");
    edema.addColorStop(0.7, "rgba(92, 100, 112, 0.55)");
    edema.addColorStop(1.0, "rgba(110, 118, 130, 0)");
    ctx.fillStyle = edema;
    ctx.beginPath();
    ctx.arc(lx, ly, 34, 0, Math.PI * 2);
    ctx.fill();

    // Enhancing hyperintense ring + necrotic core
    const ring = ctx.createRadialGradient(lx, ly, 3, lx, ly, 19);
    ring.addColorStop(0.0, "#3A404B");
    ring.addColorStop(0.48, "#7D8796");
    ring.addColorStop(0.72, "#F2F5FA");
    ring.addColorStop(0.92, "#D2DAE6");
    ring.addColorStop(1.0, "rgba(180, 190, 205, 0)");
    ctx.fillStyle = ring;
    ctx.beginPath();
    ctx.arc(lx, ly, 19, 0, Math.PI * 2);
    ctx.fill();
  } else if (preset.id === "meningioma") {
    // Right Parietal Extra-Axial Dural-Based Homogeneous Mass
    const mx = 52;
    const my = 32;
    const mass = ctx.createRadialGradient(mx, my, 2, mx, my, 24);
    mass.addColorStop(0.0, "#FAFCFF");
    mass.addColorStop(0.62, "#E4EAF3");
    mass.addColorStop(0.88, "#9CA7B8");
    mass.addColorStop(1.0, "rgba(150, 160, 175, 0)");
    ctx.fillStyle = mass;
    ctx.beginPath();
    ctx.ellipse(mx, my, 21, 26, -0.45, 0, Math.PI * 2);
    ctx.fill();

    // Dural tail enhancement
    ctx.strokeStyle = "rgba(235, 242, 250, 0.8)";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.arc(0, 0, 89, 0.25, 0.85);
    ctx.stroke();
  } else if (preset.id === "pituitary") {
    // Central Sellar / Suprasellar Hyperintense Lesion
    const px = 0;
    const py = 12;
    const sellar = ctx.createRadialGradient(px, py, 2, px, py, 18);
    sellar.addColorStop(0.0, "#FFFFFF");
    sellar.addColorStop(0.55, "#DFE7F2");
    sellar.addColorStop(0.86, "#8893A4");
    sellar.addColorStop(1.0, "rgba(130, 140, 155, 0)");
    ctx.fillStyle = sellar;
    ctx.beginPath();
    ctx.ellipse(px, py, 16, 13, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();

  // Realistic MRI Rician / Gaussian sensor grain pass
  const imgData = ctx.getImageData(0, 0, size, size);
  const data = imgData.data;
  const seedMap: Record<MriPhantomPresetId, number> = {
    glioma: 11,
    meningioma: 23,
    pituitary: 37,
    notumor: 53,
  };
  const seed = seedMap[preset.id];

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const idx = (y * size + x) * 4;
      const grain = (deterministicNoise(x, y, seed) - 0.5) * 14;
      const val = Math.min(255, Math.max(0, Math.round(data[idx] + grain)));
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((res) => {
      if (res) resolve(res);
      else reject(new Error("Failed to encode MRI phantom PNG."));
    }, "image/png");
  });

  return new File([blob], preset.filename, { type: "image/png" });
}
