import { useRef, useState, type DragEvent } from "react";
import { ACCEPT, checkFiles, HEIC_HELP, type InputProblem } from "../../lib/imageInput";
import { ImageReview } from "./ImageReview";

/** "Upload from gallery": file picker (opens the photo library on phones) + desktop drag-and-drop. */
export function UploadTab() {
  const [file, setFile] = useState<File | null>(null);
  const [problem, setProblem] = useState<InputProblem | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const depth = useRef(0);

  const take = (files: FileList | File[] | null) => {
    if (!files) return;
    const r = checkFiles(files);
    if (r.problem) {
      setProblem(r.problem);
      return;
    }
    if (r.file) {
      setProblem(null);
      setFile(r.file);
    }
  };
  const choose = () => inputRef.current?.click();

  const onDrag = (e: DragEvent, kind: "enter" | "leave" | "over" | "drop") => {
    if (!Array.from(e.dataTransfer?.types ?? []).includes("Files")) return;
    e.preventDefault();
    if (kind === "enter") depth.current += 1;
    if (kind === "leave") depth.current = Math.max(0, depth.current - 1);
    if (kind === "drop") {
      depth.current = 0;
      take(e.dataTransfer.files);
    }
    setDragging(depth.current > 0 && kind !== "drop");
  };

  const input = (
    <input
      ref={inputRef}
      type="file"
      accept={ACCEPT}
      className="sr-only"
      tabIndex={-1}
      aria-hidden="true"
      onChange={(e) => {
        take(e.target.files);
        e.target.value = ""; // allow choosing the same file again
      }}
    />
  );

  if (file) {
    return (
      <>
        {input}
        {problem && <InlineProblem problem={problem} />}
        <ImageReview source={file} origin="gallery" onReplace={choose} onClear={() => { setFile(null); setProblem(null); }} />
      </>
    );
  }

  return (
    <div
      className={`dropzone${dragging ? " is-dragging" : ""}`}
      onDragEnter={(e) => onDrag(e, "enter")}
      onDragOver={(e) => onDrag(e, "over")}
      onDragLeave={(e) => onDrag(e, "leave")}
      onDrop={(e) => onDrag(e, "drop")}
    >
      {input}
      <div className="dropzone-inner">
        <p className="h3">Upload an MRI slice</p>
        <p className="muted">
          One JPEG, PNG or WebP image, up to 10 MB. <span className="drop-hint">Drag it here or </span>choose it from your files or photo library.
        </p>
        <button type="button" className="btn btn-primary btn-lg" onClick={choose}>Choose image</button>
        <p className="small muted dropzone-fineprint">
          Use a single de-identified slice with no names or patient details. iPhone HEIC photos work where your browser can open
          them (Safari); otherwise export as JPEG first.
        </p>
      </div>
      {problem && <InlineProblem problem={problem} />}
    </div>
  );
}

export function InlineProblem({ problem }: { problem: InputProblem }) {
  return (
    <div className="state state-error inline-problem" role="alert">
      <p className="state-title"><span className="state-icon" aria-hidden="true">!</span>{problem.title}</p>
      <p>{problem.message}</p>
      {problem.title.includes("HEIC") && !problem.message.includes(HEIC_HELP) && <p className="small">{HEIC_HELP}</p>}
    </div>
  );
}
