import { describe, expect, test } from "vitest";
import type { CriticalMomentItem } from "@/bindings";
import {
  buildFallbackMomentTree,
  buildMomentShapes,
  formatCoachDate,
  formatCoachScoreCp,
  formatMoveNumber,
  getPhaseMeta,
  getSeverityMeta,
  getTagMeta,
  parseUciSquares,
} from "../coachUtils";

describe("coachUtils score & label formatting", () => {
  test("formats centipawn and mate scores cleanly", () => {
    expect(formatCoachScoreCp(145)).toBe("+1.45");
    expect(formatCoachScoreCp(-320)).toBe("-3.20");
    expect(formatCoachScoreCp(0)).toBe("0.00");
    expect(formatCoachScoreCp(1000)).toBe("+M");
    expect(formatCoachScoreCp(-1000)).toBe("-M");
    expect(formatCoachScoreCp(950)).toBe("+M");
    expect(formatCoachScoreCp(-950)).toBe("-M");
  });

  test("maps known tags, phases, and severities to readable French labels", () => {
    expect(getTagMeta("hanging_piece")).toEqual({ label: "Pièce en prise", color: "red" });
    expect(getTagMeta("missed_tactic")).toEqual({ label: "Tactique manquée", color: "orange" });
    expect(getTagMeta("prophylaxis_failure").label).toBe("Défaut de prophylaxie");
    expect(getTagMeta("time_trouble").label).toBe("Zeitnot");
    expect(getTagMeta("impulsive_move").label).toBe("Coup impulsif");
    expect(getTagMeta("endgame_rook").label).toBe("Finale de tours");
    expect(getTagMeta("custom_future_tag")).toEqual({
      label: "Custom Future Tag",
      color: "gray",
    });

    expect(getPhaseMeta("opening").label).toBe("Ouverture");
    expect(getPhaseMeta("middlegame").label).toBe("Milieu de jeu");
    expect(getPhaseMeta("endgame").label).toBe("Finale");

    expect(getSeverityMeta("blunder")).toEqual({ label: "Gaffe", color: "red" });
    expect(getSeverityMeta("mistake")).toEqual({ label: "Erreur", color: "orange" });
    expect(getSeverityMeta("inaccuracy")).toEqual({ label: "Imprécision", color: "yellow" });
    expect(getSeverityMeta("missed_win")).toEqual({ label: "Gain manqué", color: "grape" });
  });

  test("formats ply numbers and ISO dates", () => {
    expect(formatMoveNumber(1)).toBe("1.");
    expect(formatMoveNumber(2)).toBe("1...");
    expect(formatMoveNumber(25)).toBe("13.");
    expect(formatMoveNumber(26)).toBe("13...");
    expect(formatCoachDate("2026-04-12T18:30:00Z")).toBe("12/04/2026");
    expect(formatCoachDate(null)).toBe("—");
  });
});

describe("coachUtils Chessground shapes", () => {
  test("parses standard 4-char UCI and 5-char promotion UCI moves", () => {
    expect(parseUciSquares("e2e4")).toEqual({ orig: "e2", dest: "e4" });
    expect(parseUciSquares("e7e8q")).toEqual({ orig: "e7", dest: "e8" });
    expect(parseUciSquares("a2a1n")).toEqual({ orig: "a2", dest: "a1" });
    expect(parseUciSquares("invalid")).toBeNull();
    expect(parseUciSquares("")).toBeNull();
  });

  test("builds red played arrow and green best arrow including promotions", () => {
    const standard = buildMomentShapes({
      played_uci: "g1f3",
      best_uci: "d2d4",
    });
    expect(standard).toEqual([
      { orig: "g1", dest: "f3", brush: "red" },
      { orig: "d2", dest: "d4", brush: "green" },
    ]);

    const promotion = buildMomentShapes({
      played_uci: "e7e8n",
      best_uci: "e7e8q",
    });
    expect(promotion).toEqual([
      { orig: "e7", dest: "e8", brush: "red" },
      { orig: "e7", dest: "e8", brush: "green" },
    ]);
  });

  test("builds a fallback analysis tree with shapes and played/best variations", () => {
    const moment: CriticalMomentItem = {
      id: "db:1:1",
      source_db: "/tmp/games.duckdb",
      source_game_id: 1,
      player_name: "Alice",
      ply: 1,
      fen_before: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      played_uci: "f2f3",
      played_san: "f3",
      best_uci: "e2e4",
      best_san: "e4",
      best_pv_uci: "e2e4 e7e5",
      eval_before_cp: 20,
      eval_after_cp: -120,
      win_chance_loss: 14.5,
      severity: "mistake",
      phase: "opening",
      clock_remaining_sec: 175,
      move_time_sec: 2.1,
      is_sacrifice: false,
      tactical_tags: ["impulsive_move"],
      concepts_json: null,
      explanation_md: null,
      opponent_name: "Bob",
      player_color: "white",
      played_at: "2026-04-12T10:00:00Z",
      opening_eco: "A00",
      opening_name: "Barnes Opening",
      time_control: "180+2",
      result: "loss",
    };

    const tree = buildFallbackMomentTree(moment);
    expect(tree.headers.orientation).toBe("white");
    expect(tree.root.shapes).toEqual([
      { orig: "f2", dest: "f3", brush: "red" },
      { orig: "e2", dest: "e4", brush: "green" },
    ]);
    expect(tree.root.children.map((c) => c.san)).toEqual(["f3", "e4"]);
    expect(tree.root.children[1].children[0]?.san).toBe("e5");
  });
});
