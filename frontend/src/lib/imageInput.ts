/**
 * Client-side handling of gallery uploads and camera captures.
 *
 * Everything stays local until the user clicks "Run classifier". The bytes sent to the server are exactly the
 * image shown in the review step:
 *  - no rotation and a JPEG/PNG/WebP source -> the original file bytes (the server applies EXIF orientation,
 *    matching how the browser displays it);
 *  - otherwise -> a PNG rendered from the decoded, EXIF-oriented, rotated pixels.
 */

export const MAX_BYTES = 10 * 1024 * 1024;
export const SERVER_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const ACCEPT = "image/jpeg,image/png,image/webp,image/heic,image/heif,.jpg,.jpeg,.png,.webp,.heic,.heif";
const MAX_RENDER_SIDE = 4096; // the model sees 224×224; this keeps rotated renders within mobile canvas limits

export interface InputProblem {
  title: string;
  message: string;
}

const ext = (name: string) => name.toLowerCase().match(/\.([a-z0-9.]+)$/)?.[1] ?? "";
const isHeic = (f: File) => /^image\/hei[cf]/.test(f.type) || ["heic", "heif"].includes(ext(f.name));

export const HEIC_HELP =
  "Safari on iPhone usually converts HEIC to JPEG automatically, so uploading from Safari often works. Otherwise, on a Mac open the photo in Preview and choose File → Export → JPEG, or set iPhone Settings → Camera → Formats → Most Compatible so new photos are saved as JPEG.";

/** Quick checks before decoding: count, size, obvious wrong kinds of file. */
export function checkFiles(files: FileList | File[]): { file?: File; problem?: InputProblem } {
  const list = Array.from(files);
  if (list.length === 0) return {};
  if (list.length > 1) return { problem: { title: "One image at a time", message: "Choose a single image file." } };
  const f = list[0];
  const e = ext(f.name);
  if (f.type.startsWith("video/") || ["mp4", "mov", "m4v", "webm", "avi", "mkv"].includes(e)) {
    return { problem: { title: "Videos aren’t supported", message: "Choose a single still image (JPEG, PNG or WebP)." } };
  }
  if (["dcm", "dicom", "nii", "nii.gz", "gz", "mha", "mhd", "nrrd", "img", "hdr"].includes(e) || f.type === "application/dicom") {
    return {
      problem: {
        title: "Medical scan files aren’t supported",
        message:
          "This demo reads ordinary images only, not DICOM or NIfTI volumes. Export one de-identified 2D slice as a JPEG or PNG and upload that.",
      },
    };
  }
  if (f.size > MAX_BYTES) {
    return { problem: { title: "File too large", message: `This file is ${(f.size / 1048576).toFixed(1)} MB. The limit is 10 MB.` } };
  }
  if (f.size === 0) return { problem: { title: "Empty file", message: "The file contains no data." } };
  const looksImage = f.type.startsWith("image/") || ["jpg", "jpeg", "png", "webp", "heic", "heif"].includes(e);
  if (!looksImage) {
    return { problem: { title: "Unsupported file", message: "Choose a JPEG, PNG or WebP image." } };
  }
  if (f.type && f.type.startsWith("image/") && !SERVER_TYPES.includes(f.type) && !isHeic(f)) {
    return { problem: { title: "Unsupported image type", message: `${f.type.replace("image/", "").toUpperCase()} isn’t supported. Use JPEG, PNG or WebP.` } };
  }
  return { file: f };
}

export interface Prepared {
  blob: Blob;
  url: string; // object URL of exactly what will be sent
  width: number;
  height: number;
  mime: string;
  fitted?: { from: [number, number]; limitMb: number }; // set when shrunk / re-encoded to fit the request limit
}

/** Server request-body limit (from /api/health); 10 MB locally, 4.5 MB on Vercel. */
let uploadLimit = MAX_BYTES;
export function setUploadLimit(bytes: number | undefined) {
  if (bytes && bytes > 0) uploadLimit = Math.min(MAX_BYTES, bytes);
}
export const getUploadLimit = () => uploadLimit;

/** Decode locally (EXIF orientation applied). Throws InputProblem-shaped errors. */
export async function decode(source: Blob, name = ""): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(source, { imageOrientation: "from-image" });
  } catch {
    const heic = source instanceof File ? isHeic(source) : /^image\/hei[cf]/.test(source.type) || /\.hei[cf]$/i.test(name);
    throw heic
      ? { title: "This browser can’t open HEIC photos", message: `Convert it to JPEG first. ${HEIC_HELP}` }
      : { title: "Unreadable image", message: "The file couldn’t be decoded as an image. It may be corrupt or not an image." };
  }
}

/** Build the exact image to send for a given rotation (quarter turns clockwise). */
export async function prepare(source: Blob, bitmap: ImageBitmap, quarterTurns: number): Promise<Prepared> {
  const turns = ((quarterTurns % 4) + 4) % 4;
  if (turns === 0 && SERVER_TYPES.includes(source.type) && source.size <= uploadLimit) {
    return { blob: source, url: URL.createObjectURL(source), width: bitmap.width, height: bitmap.height, mime: source.type };
  }
  let p = await render(bitmap, turns, MAX_RENDER_SIDE, "image/png");
  const overLimit = p.blob.size > uploadLimit || source.size > uploadLimit;
  // Too big for the server's request limit: shrink (the model only sees 224×224) and fall back to high-quality JPEG.
  for (const side of [2048, 1600, 1280, 1024]) {
    if (p.blob.size <= uploadLimit) break;
    URL.revokeObjectURL(p.url);
    p = await render(bitmap, turns, side, "image/png");
    if (p.blob.size > uploadLimit) {
      URL.revokeObjectURL(p.url);
      p = await render(bitmap, turns, side, "image/jpeg");
    }
  }
  if (p.blob.size > uploadLimit) throw { title: "Image too large", message: "The image couldn’t be reduced below the upload limit." };
  const full: [number, number] = turns % 2 ? [bitmap.height, bitmap.width] : [bitmap.width, bitmap.height];
  if (overLimit) p.fitted = { from: full, limitMb: Math.round((uploadLimit / 1048576) * 10) / 10 };
  return p;
}

async function render(bitmap: ImageBitmap, turns: number, maxSide: number, mime: string): Promise<Prepared> {
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const w = Math.round(bitmap.width * scale);
  const h = Math.round(bitmap.height * scale);
  const swap = turns % 2 === 1;
  const canvas = document.createElement("canvas");
  canvas.width = swap ? h : w;
  canvas.height = swap ? w : h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw { title: "Couldn’t prepare the image", message: "Your browser couldn’t render the image." };
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((turns * Math.PI) / 2);
  ctx.drawImage(bitmap, -w / 2, -h / 2, w, h);
  const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, mime, 0.95));
  if (!blob) throw { title: "Couldn’t prepare the image", message: "Your browser couldn’t encode the image." };
  return { blob, url: URL.createObjectURL(blob), width: canvas.width, height: canvas.height, mime };
}

export function isProblem(e: unknown): e is InputProblem {
  return typeof e === "object" && e !== null && "title" in e && "message" in e;
}
