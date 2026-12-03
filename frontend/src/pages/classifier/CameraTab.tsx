import { useCallback, useEffect, useRef, useState } from "react";
import { checkFiles, type InputProblem } from "../../lib/imageInput";
import { ImageReview } from "./ImageReview";
import { InlineProblem } from "./UploadTab";

type Phase = "idle" | "starting" | "live" | "captured" | "review";

const liveSupported = () => typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia && window.isSecureContext;

/**
 * "Use camera": permission is requested only on "Open camera"; rear camera preferred; Capture / Retake / Use photo.
 * The stream is stopped after capture, when this tab unmounts (tab or page change) and when the page is hidden.
 * Falls back to the native camera picker when live capture is unavailable or denied.
 */
export function CameraTab() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [problem, setProblem] = useState<InputProblem | null>(null);
  const [still, setStill] = useState<{ blob: Blob; url: string } | null>(null);
  const [photo, setPhoto] = useState<Blob | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const nativeRef = useRef<HTMLInputElement>(null);
  const canLive = liveSupported();

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  // stop on unmount (switching tab / leaving page) and when the page is hidden or unloaded
  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === "hidden" && streamRef.current) {
        stop();
        setPhase((p) => (p === "live" || p === "starting" ? "idle" : p));
      }
    };
    document.addEventListener("visibilitychange", onHide);
    window.addEventListener("pagehide", stop);
    return () => {
      document.removeEventListener("visibilitychange", onHide);
      window.removeEventListener("pagehide", stop);
      stop();
    };
  }, [stop]);

  useEffect(() => () => {
    if (still) URL.revokeObjectURL(still.url);
  }, [still]);

  const open = async () => {
    setProblem(null);
    if (!canLive) {
      nativeRef.current?.click();
      return;
    }
    setPhase("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      streamRef.current = stream;
      setPhase("live");
    } catch (e) {
      stop();
      setPhase("idle");
      const name = (e as DOMException)?.name;
      setProblem(
        name === "NotAllowedError" || name === "SecurityError"
          ? { title: "Camera permission was denied", message: "Allow camera access in your browser’s site settings and try again, or press “Use device camera app” to take the photo with your camera app instead." }
          : name === "NotFoundError" || name === "OverconstrainedError"
            ? { title: "No camera found", message: "Press “Use device camera app”, or switch to Upload from gallery." }
            : { title: "The camera couldn’t start", message: "It may be in use by another app. Close other apps using the camera, or press “Use device camera app”." },
      );
    }
  };

  // bring the live preview / captured photo and its controls fully into view
  const stageRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (phase !== "live" && phase !== "captured") return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    stageRef.current?.scrollIntoView({ block: "start", behavior: reduce ? "auto" : "smooth" });
  }, [phase]);

  // attach the stream once the <video> is mounted
  useEffect(() => {
    if (phase === "live" && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [phase]);

  const capture = async () => {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    const blob = await new Promise<Blob | null>((r) => c.toBlob(r, "image/jpeg", 0.95));
    stop();
    if (!blob) {
      setProblem({ title: "Capture failed", message: "Try again." });
      setPhase("idle");
      return;
    }
    setStill({ blob, url: URL.createObjectURL(blob) });
    setPhase("captured");
  };

  const retake = () => {
    setStill(null);
    setPhoto(null);
    open();
  };

  const fromNative = (files: FileList | null) => {
    if (!files) return;
    const r = checkFiles(files);
    if (r.problem) return setProblem(r.problem);
    if (r.file) {
      setProblem(null);
      setPhoto(r.file);
      setPhase("review");
    }
  };

  const nativeInput = (
    <input
      ref={nativeRef}
      type="file"
      accept="image/*"
      capture="environment"
      className="sr-only"
      tabIndex={-1}
      aria-hidden="true"
      onChange={(e) => {
        fromNative(e.target.files);
        e.target.value = "";
      }}
    />
  );

  if (phase === "review" && photo) {
    return (
      <>
        {nativeInput}
        <ImageReview
          source={photo}
          origin="camera"
          replaceLabel="Retake"
          onReplace={retake}
          onClear={() => {
            setPhoto(null);
            setStill(null);
            setPhase("idle");
          }}
        />
      </>
    );
  }

  return (
    <div className="camera">
      {nativeInput}
      {phase === "live" || phase === "starting" ? (
        <div className="camera-stage" ref={stageRef}>
          <div className="camera-frame">
            <video ref={videoRef} playsInline muted autoPlay aria-label="Live camera preview" />
            {phase === "starting" && <div className="scan-loading"><span className="spinner" aria-hidden="true" /></div>}
          </div>
          <div className="camera-controls">
            <button type="button" className="btn btn-primary btn-lg" onClick={capture} disabled={phase !== "live"}>Capture</button>
            <button type="button" className="btn btn-ghost" onClick={() => { stop(); setPhase("idle"); }}>Close camera</button>
          </div>
        </div>
      ) : phase === "captured" && still ? (
        <div className="camera-stage" ref={stageRef}>
          <div className="camera-frame">
            <img src={still.url} alt="Captured photo" />
          </div>
          <div className="camera-controls">
            <button type="button" className="btn btn-primary btn-lg" onClick={() => { setPhoto(still.blob); setPhase("review"); }}>Use photo</button>
            <button type="button" className="btn btn-secondary btn-lg" onClick={retake}>Retake</button>
          </div>
        </div>
      ) : (
        <div className="dropzone camera-intro">
          <div className="dropzone-inner">
            <p className="h3">Photograph an MRI slice</p>
            <p className="muted">
              Your browser will ask for camera permission when you press Open camera. The rear camera is used when available.
              Photos of screens or film can add glare and distortion; a direct export via Upload from gallery is more faithful.
            </p>
            <div className="camera-controls">
              {canLive && <button type="button" className="btn btn-primary btn-lg" onClick={open}>Open camera</button>}
              <button type="button" className={`btn ${canLive ? "btn-secondary" : "btn-primary"} btn-lg`} onClick={() => nativeRef.current?.click()}>
                {canLive ? "Use device camera app" : "Open camera"}
              </button>
            </div>
            {!canLive && (
              <p className="small muted dropzone-fineprint">
                Live preview isn’t available here (it needs a secure https or localhost connection), so your device’s camera app opens instead.
              </p>
            )}
          </div>
        </div>
      )}
      {problem && <InlineProblem problem={problem} />}
    </div>
  );
}
