// ImageViewer (feature B): a grid of thumbnails of the 10 images of the
// selected dataset. Clicking a thumbnail selects that image.
export default function ImageViewer({ dataset, selectedId, onSelect }) {
  return (
    <section className="card">
      <h2>2. Choose an image</h2>
      <div className="thumb-grid">
        {dataset.images.map((img) => (
          <button
            key={img.id}
            className={`thumb ${img.id === selectedId ? "active" : ""}`}
            aria-pressed={img.id === selectedId}
            onClick={() => onSelect(img.id)}
            title={
              img.problems.length
                ? `Problems: ${img.problems.join(", ")}`
                : "No problems detected"
            }
          >
            <img src={img.original.path} alt={img.file} loading="lazy" />
            <span className="thumb-label">{img.file}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
