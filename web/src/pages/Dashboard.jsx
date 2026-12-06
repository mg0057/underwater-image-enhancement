// Dashboard: the main page. It keeps the app's "state" (which dataset, image
// and technique are selected, which view mode is on) and passes it down to
// the components. It also draws the Results chart for the selected dataset.
import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import DatasetSelector from "../components/DatasetSelector.jsx";
import ImageViewer from "../components/ImageViewer.jsx";
import ComparisonView from "../components/ComparisonView.jsx";
import TechniqueInfo from "../components/TechniqueInfo.jsx";
import {
  datasets,
  getDataset,
  getDatasetAverages,
  techniqueInfo,
  techniques,
} from "../data/imageData.js";

// Chart colours: the main technique is highlighted, the others are quiet.
const MAIN_COLOR = "#1f6fb5";
const OTHER_COLOR = "#b9c6d2";

export default function Dashboard() {
  // ---- State --------------------------------------------------------------
  const [datasetId, setDatasetId] = useState(datasets[0].id);
  const dataset = getDataset(datasetId);
  const [imageId, setImageId] = useState(dataset.images[0].id);
  const [techniqueSlug, setTechniqueSlug] = useState(dataset.mainTechnique.slug);
  const [viewMode, setViewMode] = useState("slider"); // "slider" | "side"
  const [enhancementOn, setEnhancementOn] = useState(true);

  const image = dataset.images.find((img) => img.id === imageId);
  const technique = image.techniques.find((t) => t.slug === techniqueSlug);

  // When the dataset changes: select its first image and its main technique.
  function handleDatasetChange(id) {
    const next = getDataset(id);
    setDatasetId(id);
    setImageId(next.images[0].id);
    setTechniqueSlug(next.mainTechnique.slug);
  }

  return (
    <>
      {/* A. Dataset selection */}
      <DatasetSelector
        datasets={datasets}
        selected={dataset}
        onSelect={handleDatasetChange}
      />

      {/* B. Image selection */}
      <ImageViewer
        dataset={dataset}
        selectedId={imageId}
        onSelect={setImageId}
      />

      {/* C + E. Before & After with interactive controls, D. technique info */}
      <section className="compare-layout">
        <ComparisonView
          dataset={dataset}
          image={image}
          technique={technique}
          techniques={techniques}
          onTechniqueChange={setTechniqueSlug}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          enhancementOn={enhancementOn}
          onEnhancementChange={setEnhancementOn}
        />
        <TechniqueInfo
          dataset={dataset}
          image={image}
          technique={technique}
          info={techniqueInfo[technique.slug]}
        />
      </section>

      {/* Results: average UIQM per technique for this dataset */}
      <ResultsChart dataset={dataset} />
    </>
  );
}

// ---------------------------------------------------------------------------
// Results section: bar chart of mean UIQM per technique (+ a table with the
// same numbers, so the values can also be read without the chart).
// ---------------------------------------------------------------------------
function ResultsChart({ dataset }) {
  const averages = useMemo(() => getDatasetAverages(dataset), [dataset]);
  const mainSlug = dataset.mainTechnique.slug;

  // Highest UIQM first.
  const rows = [...averages.techniques].sort((a, b) => b.uiqm - a.uiqm);
  const bestSlug = rows[0].slug;
  const originalUiqm = averages.original.uiqm;

  return (
    <section className="card results">
      <h2>Results: {dataset.name}</h2>
      <p className="muted">
        Mean UIQM over the {dataset.images.length} images for each technique
        (higher = better). The <strong>main technique</strong> is highlighted
        in blue; the dashed line is the original images' mean UIQM.
      </p>

      <div className="chart-box">
        <ResponsiveContainer width="100%" height={360}>
          <BarChart
            data={rows}
            layout="vertical"
            margin={{ top: 24, right: 48, bottom: 8, left: 8 }}
          >
            <CartesianGrid horizontal={false} stroke="#e7edf2" />
            <XAxis
              type="number"
              domain={[0, (max) => Math.ceil(max * 1.1 * 2) / 2]}
              tick={{ fontSize: 12, fill: "#5b6b78" }}
              stroke="#c7d2dc"
            />
            <YAxis
              type="category"
              dataKey="name"
              width={210}
              tick={{ fontSize: 12, fill: "#24323d" }}
              stroke="#c7d2dc"
            />
            <Tooltip
              cursor={{ fill: "rgba(31, 111, 181, 0.08)" }}
              formatter={(value) => [value.toFixed(3), "Mean UIQM"]}
            />
            <ReferenceLine
              x={originalUiqm}
              stroke="#5b6b78"
              strokeDasharray="5 4"
              label={{
                value: `Original ${originalUiqm.toFixed(2)}`,
                position: "top",
                fill: "#5b6b78",
                fontSize: 12,
              }}
            />
            <Bar dataKey="uiqm" radius={[0, 4, 4, 0]} barSize={22} isAnimationActive={false}>
              {rows.map((row) => (
                <Cell
                  key={row.slug}
                  fill={row.slug === mainSlug ? MAIN_COLOR : OTHER_COLOR}
                />
              ))}
              <LabelList
                dataKey="uiqm"
                position="right"
                formatter={(v) => v.toFixed(2)}
                style={{ fontSize: 12, fill: "#24323d" }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <table className="metrics-table results-table">
        <thead>
          <tr>
            <th>Technique</th>
            <th>Mean UIQM</th>
            <th>Mean UCIQE</th>
            <th>Mean entropy</th>
          </tr>
        </thead>
        <tbody>
          <tr className="row-original">
            <td>Original</td>
            <td>{originalUiqm.toFixed(3)}</td>
            <td>{averages.original.uciqe.toFixed(3)}</td>
            <td>{averages.original.entropy.toFixed(3)}</td>
          </tr>
          {rows.map((row) => (
            <tr key={row.slug}>
              <td>
                {row.name}
                {row.slug === mainSlug && <span className="badge badge-main">Main</span>}
                {row.slug === bestSlug && <span className="badge badge-best">Best by UIQM</span>}
              </td>
              <td>{row.uiqm.toFixed(3)}</td>
              <td>{row.uciqe.toFixed(3)}</td>
              <td>{row.entropy.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
