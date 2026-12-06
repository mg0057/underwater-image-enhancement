// ComparisonView (features C and E): Original vs Enhanced.
//   - Technique dropdown (all 8 techniques; "Main" and "Best by UIQM" marked)
//   - View mode: drag slider OR side-by-side
//   - Enhancement on/off (off = show the original on both sides)
//   - Zoom: opens a large view with zoom in/out and drag-to-pan
import { useCallback, useEffect, useRef, useState } from "react";
import { techniqueInfo } from "../data/imageData.js";

export default function ComparisonView({
  dataset,
  image,
  technique,
  techniques,
  onTechniqueChange,
  viewMode,
  onViewModeChange,
  enhancementOn,
  onEnhancementChange,
}) {
  // null = zoom window closed; otherwise the index of the image shown first
  const [zoomIndex, setZoomIndex] = useState(null);

  const mainSlug = dataset.mainTechnique.slug;
  const bestSlug = image.bestTechnique.slug;
  const techName = techniqueInfo[technique.slug]?.name ?? technique.name;

  // When enhancement is off, the "enhanced" side simply shows the original.
  const enhancedSrc = enhancementOn ? technique.path : image.original.path;
  const enhancedLabel = enhancementOn
    ? `Enhanced: ${techName}`
    : "Enhancement off (original)";

  // The two images used by the side-by-side view and the zoom window.
  const pair = [
    { label: "Original", src: image.original.path },
    { label: enhancedLabel, src: enhancedSrc },
  ];

  return (
    <section className="card comparison">
      <h2>3. Before &amp; After</h2>

      {/* ---- Controls --------------------------------------------------- */}
      <div className="controls">
        <label className="control">
          <span>Technique</span>
          <select
            value={technique.slug}
            onChange={(e) => onTechniqueChange(e.target.value)}
          >
            {techniques.map((t) => {
              const tags = [];
              if (t.slug === mainSlug) tags.push("Main");
              if (t.slug === bestSlug) tags.push("Best by UIQM");
              const name = techniqueInfo[t.slug]?.name ?? t.name;
              return (
                <option key={t.slug} value={t.slug}>
                  {name}
                  {tags.length ? ` — ${tags.join(", ")}` : ""}
                </option>
              );
            })}
          </select>
        </label>

        <div className="control">
          <span>View</span>
          <div className="segmented" role="group" aria-label="View mode">
            <button
              className={viewMode === "slider" ? "active" : ""}
              aria-pressed={viewMode === "slider"}
              onClick={() => onViewModeChange("slider")}
            >
              Slider
            </button>
            <button
              className={viewMode === "side" ? "active" : ""}
              aria-pressed={viewMode === "side"}
              onClick={() => onViewModeChange("side")}
            >
              Side-by-side
            </button>
          </div>
        </div>

        <label className="control toggle">
          <input
            type="checkbox"
            checked={enhancementOn}
            onChange={(e) => onEnhancementChange(e.target.checked)}
          />
          <span className="toggle-track" aria-hidden="true" />
          <span>Enhancement {enhancementOn ? "on" : "off"}</span>
        </label>

        <button className="btn btn-secondary" onClick={() => setZoomIndex(1)}>
          🔍 Zoom
        </button>
      </div>

      {/* ---- Badges for the current technique --------------------------- */}
      <div className="badge-row">
        <span className="image-name">{image.file}</span>
        {technique.slug === mainSlug && (
          <span className="badge badge-main">Main technique</span>
        )}
        {technique.slug === bestSlug && (
          <span className="badge badge-best">Best by UIQM for this image</span>
        )}
        {technique.slug !== bestSlug && (
          <button
            className="link-button"
            onClick={() => onTechniqueChange(bestSlug)}
          >
            Best by UIQM: {techniqueInfo[bestSlug]?.name ?? bestSlug}
          </button>
        )}
      </div>

      {/* ---- Images ------------------------------------------------------ */}
      {viewMode === "slider" ? (
        <BeforeAfterSlider
          beforeSrc={image.original.path}
          afterSrc={enhancedSrc}
          afterLabel={enhancedLabel}
          width={image.width}
          height={image.height}
        />
      ) : (
        <div className="side-by-side">
          {pair.map((p, i) => (
            <figure key={p.label}>
              <button
                className="zoomable"
                onClick={() => setZoomIndex(i)}
                title="Click to zoom"
              >
                <img
                  src={p.src}
                  alt={`${p.label} – ${image.file}`}
                  style={{ aspectRatio: `${image.width} / ${image.height}` }}
                />
              </button>
              <figcaption>{p.label}</figcaption>
            </figure>
          ))}
        </div>
      )}

      {image.problems.length > 0 && (
        <p className="muted small">
          Problems found in this image: {image.problems.join(", ")}
        </p>
      )}

      {zoomIndex !== null && (
        <ZoomModal
          images={pair}
          startIndex={zoomIndex}
          onClose={() => setZoomIndex(null)}
        />
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Before/After drag slider. The enhanced image is underneath; the original is
// on top and cut off ("clipped") at the slider position. Pointer events work
// for both mouse and touch. Arrow keys move the slider too (accessibility).
// ---------------------------------------------------------------------------
function BeforeAfterSlider({ beforeSrc, afterSrc, afterLabel, width, height }) {
  const [pos, setPos] = useState(50); // slider position in % from the left
  const boxRef = useRef(null);
  const dragging = useRef(false);

  // Convert the pointer's x position into a percentage of the image width.
  const moveTo = useCallback((clientX) => {
    const rect = boxRef.current.getBoundingClientRect();
    const percent = ((clientX - rect.left) / rect.width) * 100;
    setPos(Math.min(100, Math.max(0, percent)));
  }, []);

  function handlePointerDown(e) {
    dragging.current = true;
    // Keep receiving moves even if the pointer leaves the box while dragging.
    e.currentTarget.setPointerCapture(e.pointerId);
    moveTo(e.clientX);
  }
  function handlePointerMove(e) {
    if (dragging.current) moveTo(e.clientX);
  }
  function stopDragging() {
    dragging.current = false;
  }
  function handleKeyDown(e) {
    if (e.key === "ArrowLeft") setPos((p) => Math.max(0, p - 5));
    if (e.key === "ArrowRight") setPos((p) => Math.min(100, p + 5));
  }

  return (
    <div
      ref={boxRef}
      className="slider"
      style={{ aspectRatio: `${width} / ${height}` }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={stopDragging}
      onPointerCancel={stopDragging}
    >
      <img src={afterSrc} alt={afterLabel} draggable="false" />
      <img
        src={beforeSrc}
        alt="Original"
        draggable="false"
        className="slider-before"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
      />
      <span className="slider-label left">Original</span>
      <span className="slider-label right">{afterLabel}</span>
      <div
        className="slider-handle"
        style={{ left: `${pos}%` }}
        role="slider"
        tabIndex={0}
        aria-label="Before/after position"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pos)}
        onKeyDown={handleKeyDown}
      >
        <span className="slider-knob">⇔</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Zoom window: large view with zoom in/out (buttons or mouse wheel) and
// drag-to-pan. Switch between Original and Enhanced inside. Esc closes.
// ---------------------------------------------------------------------------
function ZoomModal({ images, startIndex, onClose }) {
  const [index, setIndex] = useState(startIndex);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const drag = useRef(null); // where the current drag started

  const MIN = 1;
  const MAX = 8;
  const zoom = (factor) =>
    setScale((s) => Math.min(MAX, Math.max(MIN, s * factor)));
  const reset = () => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  // Fully zoomed out: move the image back to the centre.
  useEffect(() => {
    if (scale === 1) setOffset({ x: 0, y: 0 });
  }, [scale]);

  // Close with the Esc key, and stop the page behind from scrolling while
  // the window is open (so the mouse wheel only zooms).
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = oldOverflow;
    };
  }, [onClose]);

  function handlePointerDown(e) {
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX - offset.x, y: e.clientY - offset.y };
  }
  function handlePointerMove(e) {
    if (!drag.current) return;
    setOffset({ x: e.clientX - drag.current.x, y: e.clientY - drag.current.y });
  }
  function handlePointerUp() {
    drag.current = null;
  }
  function handleWheel(e) {
    zoom(e.deltaY < 0 ? 1.2 : 1 / 1.2);
  }

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => e.target === e.currentTarget && onClose()}
      role="dialog"
      aria-modal="true"
      aria-label="Zoomed image"
    >
      <div className="modal">
        <div className="modal-toolbar">
          <div className="segmented">
            {images.map((img, i) => (
              <button
                key={img.label}
                className={i === index ? "active" : ""}
                aria-pressed={i === index}
                onClick={() => setIndex(i)}
              >
                {img.label}
              </button>
            ))}
          </div>
          <div className="zoom-buttons">
            <button className="btn btn-secondary" onClick={() => zoom(1 / 1.5)} aria-label="Zoom out">−</button>
            <span className="zoom-level">{Math.round(scale * 100)}%</span>
            <button className="btn btn-secondary" onClick={() => zoom(1.5)} aria-label="Zoom in">+</button>
            <button className="btn btn-secondary" onClick={reset}>Reset</button>
            <button className="btn" onClick={onClose} aria-label="Close">✕ Close</button>
          </div>
        </div>
        <div
          className={`modal-stage ${scale > 1 ? "can-pan" : ""}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onWheel={handleWheel}
        >
          <img
            src={images[index].src}
            alt={images[index].label}
            draggable="false"
            style={{
              transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
            }}
          />
        </div>
        <p className="muted small modal-hint">
          Scroll or use + / − to zoom, drag to move around, Esc to close.
        </p>
      </div>
    </div>
  );
}
