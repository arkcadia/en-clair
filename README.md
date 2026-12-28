<br />
<div align="center">
  <a href="https://github.com/franciscoBSalgueiro/en-croissant">
    <img width="115" height="115" src="https://github.com/franciscoBSalgueiro/en-croissant/blob/master/src-tauri/icons/icon.png" alt="Logo">
  </a>

<h3 align="center">En Croissant</h3>

  <p align="center">
    The Ultimate Chess Toolkit
    <br />
    <a href="https://www.encroissant.org"><strong>encroissant.org</strong></a>
    <br />
    <br />
    <a href="https://discord.gg/tdYzfDbSSW">Discord Server</a>
    ·
    <a href="https://www.encroissant.org/download">Download</a>
    .
    <a href="https://www.encroissant.org/docs">Explore the docs</a>
  </p>
</div>

En-Croissant is an open-source, cross-platform chess GUI that aims to be powerful, customizable and easy to use.

This fork extends En-Croissant with an isolated, local-first **Chess Coach & Game Review** module (`src-tauri/src/coach/` + `src/components/coach/`) backed by its own DuckDB database (`<appDataDir>/coach.duckdb`) so your game databases remain untouched.

## Features

- Store and analyze your games from [lichess.org](https://lichess.org) and [chess.com](https://chess.com)
- Multi-engine analysis. Supports all UCI engines
- Prepare a repertoire and train it with spaced repetition
- Simple engine and database installation and management
- Create, manage and search databases containing millions of games with advanced filtering and fast position search

### Chess Coach & Game Review

- **Chess.com-style Game Review & Guided Walkthrough** (in the board's **Coach** tab):
  - Elo-calibrated Expected Points, **11 move classifications** (`book`, `brilliant`, `great`, `best`, `excellent`, `good`, `tricky`, `inaccuracy`, `mistake`, `miss`, `blunder`), phase grades (Opening / Middlegame / Endgame), and Estimated Game Rating.
  - Single-pass MultiPV=2 evaluation with full move history, free refutation PV, and targeted Null-Move Threat probes.
  - Instant 0 ms interactive Coach Bubbles with hoverable/clickable board highlights, plus non-destructive inline **Show** (autoplay), zero-spoiler **Retry**, **Best** preview, and bidirectional PGN sync.
  - Automatic zero-recompute import when a report has already been generated in the native **Analysis** tab.
- **Multi-Game Bias Diagnostics** (`/coach`):
  - Incremental, cancellable batch analysis with bounded memory/CPU usage, deterministic tactical & time-management tagging (`hanging_piece`, `missed_tactic`, `prophylaxis_failure`, `bad_trade`, `time_trouble`, `impulsive_move`, `overthinking_error`, endgame subtypes), tilt detection, and prioritized training recommendations.
- **Grounded Socratic AI Coach**:
  - Pure Rust (`shakmaty`) symbolic fact extraction (pins, forks, overloaded defenders, king safety, pawn structure, activity, refutation & threat outcomes) driving **Ollama** (local), **OpenAI-compatible** APIs, or **100% offline** explanations with a deterministic anti-hallucination and anti-spoiler verifier (`verify_grounding`) and 3-tier Socratic hints.
- **FSRS Spaced Repetition Trainer**:
  - FSRS-4.5 review deck generated from your own critical moments, interactive `<Chessground />` drills with repeated-blunder alerts, and similar-puzzle discovery from local `.duckdb` puzzle databases.
- **Real-Life Repertoire Optimizer**:
  - Audits `.pgn` repertoires (or your actual played openings) against your games and the Lichess Opening Explorer (with DuckDB caching) to surface uncovered lines, underperforming lines, pruning candidates, and grounded strategic idea sheets.
- **Human Sparring Partner (Maia Chess + Live Safety Net)**:
  - Thematic sparring scenarios built from your own games, automatic Maia profile detection (`Nodes(1)`), and a live non-spoiler anti-bias safety net combining 0 ms `shakmaty` checks with an optional Stockfish referee.

![Stockfish, Leela Chess Zero, and Komodo analyzing the same position in En Croissant](https://raw.githubusercontent.com/franciscoBSalgueiro/encroisssant-site/master/public/showcase.webp)

## Building from source

Refer to the [Tauri documentation](https://tauri.app/start/prerequisites/) for the requirements on your platform.

En-Croissant uses pnpm as the package manager for dependencies. Refer to the [pnpm install instructions](https://pnpm.io/installation) for how to install it on your platform.

```bash
git clone https://github.com/arkcadia/en-clair
cd en-clair
pnpm install
pnpm build
```

The built binary can be found at `src-tauri/target/release`.

### macOS `.app` bundle (local unsigned build)

```bash
pnpm tauri build --bundles app --config '{"bundle":{"createUpdaterArtifacts":false}}'
rm -rf /Applications/en-croissant.app
cp -R src-tauri/target/release/bundle/macos/en-croissant.app /Applications/
```

### Running tests

```bash
# Rust Coach backend tests
cargo test --manifest-path src-tauri/Cargo.toml coach

# Frontend Vitest suite
pnpm test
```

## Donate

If you wish to support the development of this GUI, you can do so [here](https://encroissant.org/support). All donations are greatly appreciated!

## Contributing

For contributing to this project please refer to the [Contributing guide](./CONTRIBUTING.md).

## License

This software is licensed under GPL-3.0 License.
Some bundled chess piece sets are distributed under separate licenses.
