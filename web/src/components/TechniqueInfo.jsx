// TechniqueInfo (feature D): explains the selected technique and shows its
// numbers for the selected image: description, why it was selected, result,
// a metrics table (original vs enhanced), Improved / Not improved badges,
// and - for the adaptive pipeline - every step with its reason.
import { brightnessNote, metricsNote } from "../data/imageData.js";

// Rows of the metrics table: [key in the data, label, decimals]
const METRIC_ROWS = [
  ["uiqm", "UIQM", 3],
  ["uciqe", "UCIQE", 3],
  ["entropy", "Entropy", 3],
  ["avg_gradient", "Average gradient", 2],
  ["brightness", "Brightness", 1],
  ["contrast", "Contrast", 1],
];

// Labels of the quality aspects (keys match the "improved" flags).
const ASPECTS = [
  ["color", "Color"],
  ["contrast", "Contrast"],
  ["brightness", "Brightness"],
  ["visibility", "Visibility"],
  ["sharpness", "Sharpness"],
  ["overall", "Overall quality"],
];

export default function TechniqueInfo({ dataset, image, technique, info }) {
  const isMain = technique.slug === dataset.mainTechnique.slug;
  const isBest = technique.slug === image.bestTechnique.slug;
  const before = image.original.metrics;
  const after = technique.metrics;

  return (
    <aside className="card technique-info">
      <h2>{info?.name ?? technique.name}</h2>
      <div className="badge-row">
        {isMain && <span className="badge badge-main">Main for {dataset.name}</span>}
        {isBest && <span className="badge badge-best">Best by UIQM</span>}
      </div>

      <p>{info?.description}</p>

      <h3>Why it was selected</h3>
      <p>{info?.whySelected?.[dataset.id]}</p>

      <h3>Result / observation</h3>
      <p>{info?.result?.[dataset.id]}</p>

      <h3>Metrics for {image.file}</h3>
      <table className="metrics-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Original</th>
            <th>Enhanced</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {METRIC_ROWS.map(([key, label, decimals]) => {
            const diff = after[key] - before[key];
            return (
              <tr key={key}>
                <td>{label}</td>
                <td>{before[key].toFixed(decimals)}</td>
                <td>{after[key].toFixed(decimals)}</td>
                <td className={diff > 0 ? "up" : diff < 0 ? "down" : ""}>
                  {diff > 0 ? "▲ +" : diff < 0 ? "▼ " : ""}
                  {diff.toFixed(decimals)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <h3>Compared with the original</h3>
      <ul className="improved-list">
        {ASPECTS.map(([key, label]) => {
          const value = technique.improved[key];
          const ok = value === "Improved";
          return (
            <li key={key}>
              <span>{label}</span>
              <span className={`badge ${ok ? "badge-good" : "badge-neutral"}`}>
                {ok ? "✓ " : "– "}
                {value}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="muted small">{brightnessNote}</p>

      {technique.steps && (
        <>
          <h3>Steps applied (adaptive decisions)</h3>
          <ol className="steps">
            {technique.steps.map((step) => (
              <li
                key={step}
                className={
                  /applied/i.test(step) && !/skipped|undone/i.test(step)
                    ? "step-applied"
                    : "step-skipped"
                }
              >
                {step}
              </li>
            ))}
          </ol>
        </>
      )}

      <details className="metrics-note">
        <summary>How are these measured?</summary>
        <p className="small">{metricsNote}</p>
      </details>
    </aside>
  );
}
