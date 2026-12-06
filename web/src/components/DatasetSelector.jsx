// DatasetSelector (feature A): one button per dataset, plus the selected
// dataset's description, number of images and the problems found in Task 1.
import { datasetLabels, techniqueInfo } from "../data/imageData.js";

export default function DatasetSelector({ datasets, selected, onSelect }) {
  return (
    <section className="card">
      <h2>1. Choose a dataset</h2>

      <div className="button-row" role="group" aria-label="Datasets">
        {datasets.map((d) => (
          <button
            key={d.id}
            className={`btn btn-dataset ${d.id === selected.id ? "active" : ""}`}
            aria-pressed={d.id === selected.id}
            onClick={() => onSelect(d.id)}
          >
            {datasetLabels[d.id] ?? d.name}
          </button>
        ))}
      </div>

      <div className="dataset-details">
        <div>
          <h3>
            {selected.name} – {selected.fullName}
          </h3>
          <p>{selected.description}</p>
          <p className="muted">
            {selected.images.length} sample images shown (full dataset:{" "}
            {selected.totalImages.toLocaleString()} images).
          </p>
          <p>
            <strong>Main technique:</strong>{" "}
            {techniqueInfo[selected.mainTechnique.slug]?.name ??
              selected.mainTechnique.name}
          </p>
        </div>

        <div>
          <h4>Problems found (Task 1 analysis)</h4>
          <ul className="problem-list">
            {selected.problems.map((p) => (
              <li key={p.problem} className={p.main ? "main-problem" : ""}>
                <span>{p.problem}</span>
                <span className="problem-count">
                  {p.images}/{p.total} images
                </span>
                {/* Visual share of images with this problem */}
                <span className="problem-bar" aria-hidden="true">
                  <span style={{ width: `${(p.images / p.total) * 100}%` }} />
                </span>
              </li>
            ))}
          </ul>
          <p className="muted small">
            Bold = main problem (found in at least half of the images).
          </p>
        </div>
      </div>
    </section>
  );
}
