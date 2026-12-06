// App: the page frame - header, the dashboard (all content) and the footer.
import Dashboard from "./pages/Dashboard.jsx";
import "./App.css";

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <div className="container">
          <h1>Underwater Image Enhancement – Mehak Gul</h1>
          <p className="app-subtitle">
            Original → Technique → Enhanced, on three underwater datasets
          </p>
        </div>
      </header>

      <main className="container">
        <Dashboard />
      </main>

      <footer className="app-footer">
        <div className="container">
          Mehak Gul | Roll No. 23FA-033-ST | SED327 Digital Image Processing |
          UIT University Karachi
        </div>
      </footer>
    </div>
  );
}
