import "./App.css";

function App() {
  return (
    <main className="app-container">
      <header className="header">
        <div className="brand">
          <span className="brand-icon">CS</span>
          <span>CodeSense AI</span>
        </div>

        <span className="status">
          <span className="status-dot"></span>
          Development Environment
        </span>
      </header>

      <section className="hero">
        <span className="eyebrow">
          INTELLIGENT CODE DISCOVERY
        </span>

        <h1>
          Search code by
          <span className="gradient-text"> meaning.</span>
        </h1>

        <p className="description">
          An intelligent semantic code search engine that
          understands natural-language queries and finds
          relevant implementations across source-code
          repositories.
        </p>

        <div className="search-container">
          <input
            type="text"
            placeholder="Describe the code you want to find..."
            disabled
            aria-label="Semantic code search"
          />

          <button disabled>
            Search
          </button>
        </div>

        <p className="helper-text">
          Semantic search functionality will be implemented
          in future development phases.
        </p>
      </section>

      <section className="features">
        <article className="feature-card">
          <span className="feature-number">01</span>
          <h2>Natural Language</h2>
          <p>
            Search implementations using ordinary
            descriptions instead of exact keywords.
          </p>
        </article>

        <article className="feature-card">
          <span className="feature-number">02</span>
          <h2>Custom Neural Model</h2>
          <p>
            Discover semantic relationships using our
            custom-trained neural embedding architecture.
          </p>
        </article>

        <article className="feature-card">
          <span className="feature-number">03</span>
          <h2>Multi-language</h2>
          <p>
            Build a unified search experience across
            Python, JavaScript, TypeScript, Java and C++.
          </p>
        </article>
      </section>

      <footer className="footer">
        CodeSense AI · Version 0.1.0 · Development Build
      </footer>
    </main>
  );
}

export default App;
