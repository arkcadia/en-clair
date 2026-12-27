import { describe, expect, test } from "vitest";
import type { ExplorerMoveOption } from "@/bindings";
import { getNodeAtPath } from "@/utils/treeReducer";
import {
  buildRepertoireGapShapes,
  buildTreeFromLineSan,
  formatPercent,
  getGapKindMeta,
  getPruningReasonMeta,
  inferDefaultExplorerRatings,
  inferPlayerEloFromPreview,
  scoreColor,
} from "../coachRepertoireUtils";

function makeMoveOption(uci: string, san: string): ExplorerMoveOption {
  return {
    uci,
    san,
    total_games: 1000,
    play_rate_pct: 40,
    white_win_pct: 48,
    draw_pct: 12,
    black_win_pct: 40,
  };
}

describe("coachRepertoireUtils Explorer ratings & formatting", () => {
  test("inferDefaultExplorerRatings brackets known Elo, extremes, and missing Elo", () => {
    expect(inferDefaultExplorerRatings(null)).toEqual([1400, 1600]);
    expect(inferDefaultExplorerRatings(undefined)).toEqual([1400, 1600]);
    expect(inferDefaultExplorerRatings(0)).toEqual([1400, 1600]);
    expect(inferDefaultExplorerRatings(Number.NaN)).toEqual([1400, 1600]);

    // Low extreme
    expect(inferDefaultExplorerRatings(750)).toEqual([1000, 1200]);
    expect(inferDefaultExplorerRatings(1000)).toEqual([1000, 1200]);

    // Mid brackets
    expect(inferDefaultExplorerRatings(1520)).toEqual([1400, 1600]);
    expect(inferDefaultExplorerRatings(1600)).toEqual([1600, 1800]);
    expect(inferDefaultExplorerRatings(1950)).toEqual([1800, 2000]);
    expect(inferDefaultExplorerRatings(2180)).toEqual([2000, 2200]);

    // High extreme
    expect(inferDefaultExplorerRatings(2450)).toEqual([2200, 2500]);
    expect(inferDefaultExplorerRatings(2500)).toEqual([2200, 2500]);
    expect(inferDefaultExplorerRatings(2850)).toEqual([2200, 2500]);
  });

  test("inferPlayerEloFromPreview averages only valid player Elo values", () => {
    expect(inferPlayerEloFromPreview([])).toBeNull();
    expect(
      inferPlayerEloFromPreview([
        { player_color: "white", white_elo: 1510, black_elo: 1490 },
        { player_color: "black", white_elo: 1620, black_elo: 1550 },
        { player_color: "white", white_elo: null, black_elo: 1400 },
      ]),
    ).toBe(1530);
  });

  test("maps gap kinds, pruning reasons, percentages, and score colors", () => {
    expect(getGapKindMeta("uncovered_opponent_move")).toEqual({
      label: "Coup non couvert",
      color: "orange",
    });
    expect(getGapKindMeta("underperforming_line")).toEqual({
      label: "Ligne coûteuse",
      color: "red",
    });
    expect(getGapKindMeta("unknown_kind")).toEqual({
      label: "unknown_kind",
      color: "gray",
    });

    expect(getPruningReasonMeta("too_rare")).toEqual({
      label: "Trop rare",
      color: "yellow",
    });
    expect(getPruningReasonMeta("too_deep")).toEqual({
      label: "Trop profonde",
      color: "grape",
    });
    expect(getPruningReasonMeta("other")).toEqual({
      label: "other",
      color: "gray",
    });

    expect(formatPercent(42.345)).toBe("42.3%");
    expect(formatPercent(50, 0)).toBe("50%");
    expect(formatPercent(null)).toBe("—");
    expect(formatPercent(undefined)).toBe("—");
    expect(formatPercent(Number.NaN)).toBe("—");

    expect(scoreColor(38.5)).toBe("red");
    expect(scoreColor(44.9)).toBe("red");
    expect(scoreColor(45.0)).toBe("orange");
    expect(scoreColor(54.9)).toBe("orange");
    expect(scoreColor(55.0)).toBe("green");
    expect(scoreColor(72.0)).toBe("green");
  });
});

describe("coachRepertoireUtils buildTreeFromLineSan", () => {
  test("parses multi-move SAN line and positions cursor on the final move", () => {
    const line = "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4";
    const fallbackFen =
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";

    const tree = buildTreeFromLineSan(line, fallbackFen);

    expect(tree.position).toEqual([0, 0, 0, 0, 0, 0, 0]);
    const finalNode = getNodeAtPath(tree.root, tree.position);
    expect(finalNode.san).toBe("Nxd4");
    expect(finalNode.halfMoves).toBe(7);
    expect(finalNode.fen).toBe(
      "rnbqkbnr/pp2pppp/3p4/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4",
    );
  });

  test("handles ellipses, annotations, NAGs, and comments inside SAN lines", () => {
    const line = "1. e4! 1... e5? {King's Pawn} 2. Nf3 $1 Nc6";
    const tree = buildTreeFromLineSan(line, "");
    expect(tree.position).toEqual([0, 0, 0, 0]);
    const finalNode = getNodeAtPath(tree.root, tree.position);
    expect(finalNode.san).toBe("Nc6");
    expect(finalNode.halfMoves).toBe(4);
  });

  test("falls back cleanly to fallbackFen when lineSan is invalid or empty", () => {
    const sicilianFen =
      "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";

    const invalidTree = buildTreeFromLineSan("1. QxQ99 invalidMove", sicilianFen);
    expect(invalidTree.position).toEqual([]);
    expect(invalidTree.root.fen).toBe(sicilianFen);
    expect(invalidTree.root.children).toEqual([]);

    const emptyTree = buildTreeFromLineSan("   ", sicilianFen);
    expect(emptyTree.position).toEqual([]);
    expect(emptyTree.root.fen).toBe(sicilianFen);
  });
});

describe("coachRepertoireUtils buildRepertoireGapShapes", () => {
  test("draws red trigger arrow when legal plus green and blue recommended arrows", () => {
    // White to move after 1. e4 c5
    const fen =
      "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
    const shapes = buildRepertoireGapShapes({
      fen,
      trigger_move_uci: "f2f4",
      recommended_moves: [
        makeMoveOption("g1f3", "Nf3"),
        makeMoveOption("b1c3", "Nc3"),
        makeMoveOption("c2c3", "c3"),
      ],
    });

    expect(shapes).toEqual([
      { orig: "f2", dest: "f4", brush: "red" },
      { orig: "g1", dest: "f3", brush: "green" },
      { orig: "b1", dest: "c3", brush: "blue" },
    ]);
  });

  test("omits trigger arrow when it is not legal in gap.fen (e.g. uncovered opponent move)", () => {
    // gap.fen is AFTER 1. e4 c5 (White to move); trigger_move_uci is Black's c7c5
    const fen =
      "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
    const shapes = buildRepertoireGapShapes({
      fen,
      trigger_move_uci: "c7c5",
      recommended_moves: [makeMoveOption("g1f3", "Nf3")],
    });

    expect(shapes).toEqual([{ orig: "g1", dest: "f3", brush: "green" }]);
  });

  test("supports 5-char promotion UCI moves and deduplicates identical orig:dest pairs", () => {
    const promoFen = "6k1/4P3/8/8/8/8/P7/4K3 w - - 0 1";

    // Distinct trigger + promotion recommended move + duplicate promotion square
    const distinct = buildRepertoireGapShapes({
      fen: promoFen,
      trigger_move_uci: "a2a4",
      recommended_moves: [
        makeMoveOption("e7e8q", "e8=Q+"),
        makeMoveOption("e7e8r", "e8=R+"),
        makeMoveOption("a2a3", "a3"),
      ],
    });
    expect(distinct).toEqual([
      { orig: "a2", dest: "a4", brush: "red" },
      { orig: "e7", dest: "e8", brush: "green" },
      { orig: "a2", dest: "a3", brush: "blue" },
    ]);

    // Trigger shares squares with top recommended move -> deduplicated in favor of green
    const overlapping = buildRepertoireGapShapes({
      fen: promoFen,
      trigger_move_uci: "e7e8n",
      recommended_moves: [makeMoveOption("e7e8q", "e8=Q+")],
    });
    expect(overlapping).toEqual([{ orig: "e7", dest: "e8", brush: "green" }]);
  });
});
