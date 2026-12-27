import { describe, expect, test } from "vitest";
import { getNodeAtPath } from "@/utils/treeReducer";
import {
  buildSparringReviewTree,
  buildSparringShapes,
  detectFrontendMaiaProfile,
  getSparringCategoryMeta,
  getSparringTerminationLabel,
} from "../coachSparringUtils";

describe("coachSparringUtils Maia detection & metadata", () => {
  test("detects Maia by name and WeightsFile and defaults to Nodes(1)", () => {
    const byName = detectFrontendMaiaProfile({
      name: "Maia 1500",
      path: "/engines/lc0",
      settings: [],
      elo: null,
    });
    expect(byName).toEqual({
      isMaia: true,
      detectedElo: 1500,
      defaultGoMode: { t: "Nodes", c: 1 },
      badgeLabel: "Maia 1500",
    });

    const byWeights = detectFrontendMaiaProfile({
      name: "Lc0 Human",
      path: "/engines/lc0",
      settings: [{ name: "WeightsFile", value: "/weights/maia-1900.pb.gz" }],
      elo: null,
    });
    expect(byWeights.isMaia).toBe(true);
    expect(byWeights.detectedElo).toBe(1900);
    expect(byWeights.defaultGoMode).toEqual({ t: "Nodes", c: 1 });
    expect(byWeights.badgeLabel).toBe("Maia 1900");

    const stockfish = detectFrontendMaiaProfile({
      name: "Stockfish 17",
      path: "/engines/stockfish",
      settings: [{ name: "Threads", value: 4 }],
      elo: 3500,
    });
    expect(stockfish.isMaia).toBe(false);
    expect(stockfish.detectedElo).toBeNull();
    expect(stockfish.defaultGoMode).toEqual({ t: "Time", c: 500 });
    expect(stockfish.badgeLabel).toBeNull();
  });

  test("maps scenario categories and termination labels cleanly", () => {
    expect(getSparringCategoryMeta("convert_advantage")).toEqual({
      label: "Convertir +2",
      color: "teal",
    });
    expect(getSparringCategoryMeta("endgame_drill").label).toBe("Finales");
    expect(getSparringTerminationLabel("checkmate")).toBe("Échec et mat");
    expect(getSparringTerminationLabel("complete_drill")).toBe("Drill terminé");
    expect(getSparringTerminationLabel(null)).toBe("—");
  });
});

describe("coachSparringUtils anti-spoiler shapes", () => {
  test("emits only deduplicated yellow highlight circles during safety_warning and never arrows", () => {
    expect(buildSparringShapes(null)).toEqual([]);

    expect(
      buildSparringShapes({
        status: "playing",
        pending_warning: {
          triggered: true,
          matched_biases: ["hanging_piece"],
          severity: "blunder",
          warning_title: "Alerte",
          warning_message: "Vérifie e5",
          focus_squares: ["e5"],
          estimated_win_chance_loss: null,
          used_referee: false,
        },
      }),
    ).toEqual([]);

    const shapes = buildSparringShapes({
      status: "safety_warning",
      pending_warning: {
        triggered: true,
        matched_biases: ["hanging_piece"],
        severity: "blunder",
        warning_title: "Filet de sécurité",
        warning_message: "Vérifie tes pièces",
        focus_squares: ["e5", "E5", "c3", "invalid"],
        estimated_win_chance_loss: 22.4,
        used_referee: true,
      },
    });

    expect(shapes).toEqual([
      { orig: "e5", brush: "yellow" },
      { orig: "c3", brush: "yellow" },
    ]);
    for (const shape of shapes) {
      expect("dest" in shape).toBe(false);
    }
  });
});

describe("coachSparringUtils buildSparringReviewTree", () => {
  test("reconstructs a navigable tree from a custom FEN including UCI promotions", () => {
    const customFen = "6k1/4P3/8/8/8/8/8/4K3 w - - 0 40";
    const tree = buildSparringReviewTree(customFen, ["e7e8q", "g8h7", "e8e4"]);

    expect(tree.root.fen).toBe(customFen);
    expect(tree.position).toEqual([0, 0, 0]);

    const first = getNodeAtPath(tree.root, [0]);
    expect(first.san).toBe("e8=Q+");

    const second = getNodeAtPath(tree.root, [0, 0]);
    expect(second.san).toBe("Kh7");

    const third = getNodeAtPath(tree.root, [0, 0, 0]);
    expect(third.san).toBe("Qe4+");
  });
});
