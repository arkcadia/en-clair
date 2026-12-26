import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import type { MantineColor } from "@mantine/core";
import { Chess, parseSquare, parseUci } from "chessops";
import { chessgroundDests } from "chessops/compat";
import { makeFen, parseFen } from "chessops/fen";
import { makeSan } from "chessops/san";
import type { Dispatch, SetStateAction } from "react";
import type {
  CoachExplanationResult,
  CriticalMomentItem,
  SimilarPuzzleItem,
  SrsQueueCard,
} from "@/bindings";
import { genID, type Tab } from "@/utils/tabs";
import { createNode, defaultTree, type TreeState } from "@/utils/treeReducer";
import { buildExplanationShapes } from "./coachBoardContext";
import { parseUciSquares } from "./coachUtils";

export type SrsRatingValue = "again" | "hard" | "good" | "easy";

export interface SrsRatingMeta {
  value: SrsRatingValue;
  label: string;
  color: MantineColor;
}

const RATING_META: Record<SrsRatingValue, SrsRatingMeta> = {
  again: { value: "again", label: "À revoir", color: "red" },
  hard: { value: "hard", label: "Difficile", color: "orange" },
  good: { value: "good", label: "Bien", color: "green" },
  easy: { value: "easy", label: "Facile", color: "blue" },
};

export const SRS_RATING_ORDER: readonly SrsRatingValue[] = [
  "again",
  "hard",
  "good",
  "easy",
];

export function getSrsRatingMeta(rating: SrsRatingValue): SrsRatingMeta {
  return RATING_META[rating];
}

export function normalizeSrsRating(rating: string | null | undefined): SrsRatingValue {
  const normalized = (rating ?? "").trim().toLowerCase();
  if (
    normalized === "again" ||
    normalized === "hard" ||
    normalized === "good" ||
    normalized === "easy"
  ) {
    return normalized;
  }
  return "good";
}

/**
 * Formats an FSRS review interval expressed in hours into a concise French label:
 * - `< 1h` -> rounded minutes (min `"1 min"`)
 * - `< 24h` -> rounded hours (`"12 h"`)
 * - `< 720h` (30d) -> rounded days (`"4 j"`)
 * - `< 8760h` (365d) -> rounded months (`"2 mois"`)
 * - `>= 8760h` -> years with French decimal comma (`"1,2 an"`, `"2 ans"`)
 */
export function formatSrsIntervalHours(hours: number): string {
  if (!Number.isFinite(hours) || hours <= 0) {
    return "1 min";
  }
  if (hours < 1) {
    const mins = Math.max(1, Math.round(hours * 60));
    if (mins >= 60) {
      return "1 h";
    }
    return `${mins} min`;
  }
  if (hours < 24) {
    const roundedHours = Math.max(1, Math.round(hours));
    if (roundedHours >= 24) {
      return "1 j";
    }
    return `${roundedHours} h`;
  }
  if (hours < 720) {
    const days = Math.max(1, Math.round(hours / 24));
    if (days >= 30) {
      return "1 mois";
    }
    return `${days} j`;
  }
  if (hours < 8760) {
    const months = Math.max(1, Math.round(hours / 720));
    if (months >= 12) {
      return "1 an";
    }
    return `${months} mois`;
  }
  const years = Math.round((hours / 8760) * 10) / 10;
  const formatted = Number.isInteger(years)
    ? String(years)
    : years.toFixed(1).replace(".", ",");
  return `${formatted} ${years >= 2 ? "ans" : "an"}`;
}

function parseChessPosition(fen: string): Chess | null {
  const setupRes = parseFen(fen.trim());
  if (!setupRes.isOk) return null;
  const posRes = Chess.fromSetup(setupRes.value);
  if (!posRes.isOk) return null;
  return posRes.value;
}

export function computeLegalDests(fen: string): Map<Key, Key[]> {
  const pos = parseChessPosition(fen);
  if (!pos) return new Map();
  return chessgroundDests(pos) as Map<Key, Key[]>;
}

export function getTurnColor(fen: string): "white" | "black" {
  const pos = parseChessPosition(fen);
  if (pos) return pos.turn;
  const parts = fen.trim().split(/\s+/);
  return parts[1] === "b" ? "black" : "white";
}

/**
 * Detects whether moving from `orig` to `dest` in `fen` is a legal pawn promotion
 * (a pawn reaching rank 8 for White or rank 1 for Black).
 */
export function isPromotionMove(fen: string, orig: string, dest: string): boolean {
  const pos = parseChessPosition(fen);
  if (!pos) return false;
  const from = parseSquare(orig.trim().toLowerCase());
  const to = parseSquare(dest.trim().toLowerCase());
  if (from === undefined || to === undefined) return false;

  const piece = pos.board.get(from);
  if (!piece || piece.role !== "pawn" || piece.color !== pos.turn) {
    return false;
  }

  const targetRank = dest.trim()[1];
  const isPromotionRank =
    (piece.color === "white" && targetRank === "8") ||
    (piece.color === "black" && targetRank === "1");
  if (!isPromotionRank) return false;

  return pos.isLegal({ from, to, promotion: "queen" });
}

/**
 * Applies a sequence of UCI moves onto `fen` using `chessops`, returning:
 * - `fens`: `[fen, fenAfterMove1, fenAfterMove2, ...]`
 * - `sans`: `[sanMove1, sanMove2, ...]`
 */
export function applyUciSequence(
  fen: string,
  uciMoves: string[],
): { fens: string[]; sans: string[] } {
  const startPos = parseChessPosition(fen);
  if (!startPos) {
    return { fens: [fen], sans: [] };
  }

  const pos = startPos.clone();
  const fens: string[] = [makeFen(pos.toSetup())];
  const sans: string[] = [];

  for (const rawUci of uciMoves) {
    const trimmed = rawUci.trim().toLowerCase();
    if (!trimmed) continue;
    const move = parseUci(trimmed);
    if (!move || !pos.isLegal(move)) {
      break;
    }
    const san = makeSan(pos, move);
    pos.play(move);
    sans.push(san);
    fens.push(makeFen(pos.toSetup()));
  }

  return { fens, sans };
}

/**
 * Anti-spoiler Chessground shapes builder for the SRS interactive drill board:
 * - Unsolved & hint level 0–1: ALWAYS `[]` (no arrows, no circles)
 * - Unsolved & hint level 2: yellow circles only (`orig`, no `dest`), never arrows
 * - Solved or hint level >= 3: green best arrow (+ red played arrow when provided via hintResult)
 */
export function buildSrsBoardShapes({
  solved,
  hintLevelUsed,
  hintResult,
  bestUci,
}: {
  solved: boolean;
  hintLevelUsed: number;
  hintResult: Pick<CoachExplanationResult, "highlight_squares" | "arrows"> | null;
  bestUci: string;
}): DrawShape[] {
  if (!solved) {
    if (hintLevelUsed <= 1) {
      return [];
    }
    if (hintLevelUsed === 2) {
      return hintResult ? buildExplanationShapes(hintResult, "socratic_hint", 2) : [];
    }
  }

  if (hintResult && hintResult.arrows.length > 0) {
    return buildExplanationShapes(hintResult, "socratic_hint", 3);
  }

  const bestSquares = parseUciSquares(bestUci);
  if (!bestSquares) return [];
  return [{ orig: bestSquares.orig, dest: bestSquares.dest, brush: "green" }];
}

/**
 * Converts an `SrsQueueCard` into a `CriticalMomentItem` compatible with
 * `openCriticalMomentInBoardTab`.
 */
export function srsCardToCriticalMoment(card: SrsQueueCard): CriticalMomentItem {
  return {
    id: card.moment_id,
    source_db: card.source_db,
    source_game_id: card.source_game_id,
    player_name: card.player_name,
    ply: card.ply,
    fen_before: card.fen_before,
    played_uci: card.played_uci,
    played_san: card.played_san,
    best_uci: card.best_uci,
    best_san: card.best_san,
    best_pv_uci: card.best_pv_uci,
    eval_before_cp: card.eval_before_cp,
    eval_after_cp: card.eval_after_cp,
    win_chance_loss: card.win_chance_loss,
    severity: card.severity,
    phase: card.phase,
    clock_remaining_sec: null,
    move_time_sec: null,
    is_sacrifice: false,
    tactical_tags: card.tactical_tags,
    concepts_json: null,
    explanation_md: null,
    opponent_name: card.opponent_name,
    player_color: card.player_color,
    played_at: card.played_at,
    opening_eco: card.opening_eco,
    opening_name: card.opening_name,
    time_control: card.time_control,
    result: card.result,
  };
}

/**
 * Builds an analysis `TreeState` for a Lichess puzzle:
 * plays the opponent's setup move (`moves[0]`) so the board starts on the solver's turn
 * with the right orientation and last-move highlight.
 */
export function buildSimilarPuzzleTree(puzzle: SimilarPuzzleItem): TreeState {
  const tokens = puzzle.moves
    .split(/\s+/)
    .map((m) => m.trim())
    .filter(Boolean);
  const startPos = parseChessPosition(puzzle.fen);

  if (startPos && tokens.length > 0) {
    const setupMove = parseUci(tokens[0]);
    if (setupMove && startPos.isLegal(setupMove)) {
      const san = makeSan(startPos, setupMove);
      const nextPos = startPos.clone();
      nextPos.play(setupMove);
      const fenAfterSetup = makeFen(nextPos.toSetup());
      const solverColor = nextPos.turn;

      const tree = defaultTree(puzzle.fen);
      tree.headers = {
        ...tree.headers,
        fen: puzzle.fen,
        event: `Puzzle #${puzzle.id} (${puzzle.rating})`,
        white: solverColor === "white" ? "Vous" : "Adversaire",
        black: solverColor === "black" ? "Vous" : "Adversaire",
        orientation: solverColor,
      };

      const firstNode = createNode({
        fen: fenAfterSetup,
        move: setupMove,
        san,
        halfMoves: tree.root.halfMoves + 1,
      });
      firstNode.comment = `Puzzle #${puzzle.id} · Elo ${puzzle.rating} · Thèmes : ${puzzle.matched_themes.join(", ")}`;
      tree.root.children.push(firstNode);
      tree.position = [0];
      return tree;
    }
  }

  const fallbackOrientation = getTurnColor(puzzle.fen);
  const tree = defaultTree(puzzle.fen);
  tree.headers = {
    ...tree.headers,
    fen: puzzle.fen,
    event: `Puzzle #${puzzle.id} (${puzzle.rating})`,
    orientation: fallbackOrientation,
  };
  return tree;
}

export async function openSimilarPuzzleInBoardTab({
  puzzle,
  setTabs,
  setActiveTab,
  navigateToBoard,
}: {
  puzzle: SimilarPuzzleItem;
  setTabs: Dispatch<SetStateAction<Tab[]>>;
  setActiveTab: Dispatch<SetStateAction<string | null>>;
  navigateToBoard: () => void | Promise<void>;
}): Promise<string> {
  const tree = buildSimilarPuzzleTree(puzzle);
  const tabId = genID();
  sessionStorage.setItem(tabId, JSON.stringify({ version: 0, state: tree }));

  const tabName = `Puzzle #${puzzle.id} (${puzzle.rating})`;
  setTabs((prev) => {
    const nextTab: Tab = {
      name: tabName,
      value: tabId,
      type: "analysis",
      gameOrigin: { kind: "none" },
    };
    if (prev.length === 0 || (prev.length === 1 && prev[0].type === "new")) {
      return [nextTab];
    }
    return [...prev, nextTab];
  });
  setActiveTab(tabId);
  await navigateToBoard();
  return tabId;
}
