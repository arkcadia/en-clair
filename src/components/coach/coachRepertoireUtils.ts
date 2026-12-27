import type { DrawShape } from "@lichess-org/chessground/draw";
import type { MantineColor } from "@mantine/core";
import { parseUci } from "chessops";
import { INITIAL_FEN, makeFen } from "chessops/fen";
import { makeSan, parseSan } from "chessops/san";
import type { Dispatch, SetStateAction } from "react";
import type {
  CoachSourceGamePreview,
  ExplorerMoveOption,
  RepertoireGap,
} from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import { createTab, type Tab } from "@/utils/tabs";
import {
  createNode,
  defaultTree,
  getNodeAtPath,
  type TreeState,
} from "@/utils/treeReducer";
import { type LabelMeta, parseUciSquares } from "./coachUtils";

export const LICHESS_EXPLORER_RATINGS = [
  1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500,
] as const;

export const LICHESS_EXPLORER_SPEEDS = [
  "bullet",
  "blitz",
  "rapid",
  "classical",
] as const;

export const LICHESS_EXPLORER_SPEED_OPTIONS: Array<{
  value: (typeof LICHESS_EXPLORER_SPEEDS)[number];
  label: string;
}> = [
  { value: "bullet", label: "Bullet" },
  { value: "blitz", label: "Blitz" },
  { value: "rapid", label: "Rapide" },
  { value: "classical", label: "Classique" },
];

export const LICHESS_EXPLORER_RATING_OPTIONS: Array<{
  value: string;
  label: string;
}> = LICHESS_EXPLORER_RATINGS.map((rating) => ({
  value: String(rating),
  label: String(rating),
}));

const GAP_KIND_META: Record<string, LabelMeta> = {
  uncovered_opponent_move: { label: "Coup non couvert", color: "orange" },
  underperforming_line: { label: "Ligne coûteuse", color: "red" },
};

const PRUNING_REASON_META: Record<string, LabelMeta> = {
  too_rare: { label: "Trop rare", color: "yellow" },
  too_deep: { label: "Trop profonde", color: "grape" },
};

const RESULT_TOKENS = new Set(["1-0", "0-1", "1/2-1/2", "*"]);

/**
 * Selects the two standard Lichess Explorer rating brackets surrounding `playerElo`.
 * Falls back to `[1400, 1600]` when the player's Elo is unknown or invalid.
 */
export function inferDefaultExplorerRatings(playerElo?: number | null): number[] {
  if (
    playerElo === null ||
    playerElo === undefined ||
    !Number.isFinite(playerElo) ||
    playerElo <= 0
  ) {
    return [1400, 1600];
  }

  const ratings = LICHESS_EXPLORER_RATINGS;
  if (playerElo <= ratings[0]) {
    return [ratings[0], ratings[1]];
  }
  const lastIdx = ratings.length - 1;
  if (playerElo >= ratings[lastIdx]) {
    return [ratings[lastIdx - 1], ratings[lastIdx]];
  }

  for (let i = 0; i < lastIdx; i++) {
    if (playerElo < ratings[i + 1]) {
      return [ratings[i], ratings[i + 1]];
    }
  }

  return [ratings[lastIdx - 1], ratings[lastIdx]];
}

/**
 * Computes the average Elo of the tracked player from recent preview games.
 */
export function inferPlayerEloFromPreview(
  games: ReadonlyArray<
    Pick<CoachSourceGamePreview, "player_color" | "white_elo" | "black_elo">
  >,
): number | null {
  let sum = 0;
  let count = 0;
  for (const game of games) {
    const elo =
      game.player_color.toLowerCase() === "black"
        ? game.black_elo
        : game.white_elo;
    if (elo !== null && elo !== undefined && Number.isFinite(elo) && elo > 0) {
      sum += elo;
      count += 1;
    }
  }
  return count > 0 ? Math.round(sum / count) : null;
}

export function getGapKindMeta(kind: string): LabelMeta {
  return (
    GAP_KIND_META[kind.trim().toLowerCase()] ?? {
      label: kind,
      color: "gray",
    }
  );
}

export function getPruningReasonMeta(reason: string): LabelMeta {
  return (
    PRUNING_REASON_META[reason.trim().toLowerCase()] ?? {
      label: reason,
      color: "gray",
    }
  );
}

export function formatPercent(
  value: number | null | undefined,
  digits = 1,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${value.toFixed(digits)}%`;
}

export function scoreColor(scorePct: number): MantineColor {
  if (!Number.isFinite(scorePct)) return "gray";
  if (scorePct < 45) return "red";
  if (scorePct < 55) return "orange";
  return "green";
}

export function formatPlyAsMoves(depthPly: number): string {
  if (!Number.isFinite(depthPly) || depthPly <= 0) return "0 coup";
  const fullMoves = Math.ceil(depthPly / 2);
  return `${fullMoves} ${fullMoves > 1 ? "coups" : "coup"} (${depthPly} demi-coups)`;
}

export function getExplorerMovePlayerWinPct(
  move: Pick<ExplorerMoveOption, "white_win_pct" | "black_win_pct">,
  playerColor: string,
): number {
  return playerColor.trim().toLowerCase() === "black"
    ? move.black_win_pct
    : move.white_win_pct;
}

/**
 * Builds Chessground arrows for a repertoire gap:
 * - Red arrow for `trigger_move_uci` when legal in `gap.fen` (e.g. underperforming line)
 *   and not overlapping with the primary recommended move squares.
 * - Green arrow for `recommended_moves[0].uci` and blue arrow for the next distinct move.
 * Supports 5-character promotion UCI strings and deduplicates identical `orig:dest` pairs.
 */
export function buildRepertoireGapShapes(
  gap: Pick<RepertoireGap, "fen" | "trigger_move_uci" | "recommended_moves">,
): DrawShape[] {
  const trimmedFen = gap.fen?.trim() ?? "";
  const [pos] = trimmedFen ? positionFromFen(trimmedFen) : [null];

  const isLegalInPos = (uci: string): boolean => {
    const clean = uci.trim().toLowerCase();
    if (!parseUciSquares(clean)) return false;
    if (!pos) return true;
    const move = parseUci(clean);
    return Boolean(move && pos.isLegal(move));
  };

  const recommendedShapes: DrawShape[] = [];
  const seenKeys = new Set<string>();

  for (const option of gap.recommended_moves ?? []) {
    if (recommendedShapes.length >= 2) break;
    if (!isLegalInPos(option.uci)) continue;
    const squares = parseUciSquares(option.uci);
    if (!squares) continue;
    const key = `${squares.orig}:${squares.dest}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    recommendedShapes.push({
      orig: squares.orig,
      dest: squares.dest,
      brush: recommendedShapes.length === 0 ? "green" : "blue",
    });
  }

  const shapes: DrawShape[] = [];
  if (gap.trigger_move_uci && isLegalInPos(gap.trigger_move_uci)) {
    const triggerSquares = parseUciSquares(gap.trigger_move_uci);
    if (triggerSquares) {
      const triggerKey = `${triggerSquares.orig}:${triggerSquares.dest}`;
      if (!seenKeys.has(triggerKey)) {
        shapes.push({
          orig: triggerSquares.orig,
          dest: triggerSquares.dest,
          brush: "red",
        });
      }
    }
  }

  shapes.push(...recommendedShapes);
  return shapes;
}

function tokenizeSanLine(lineSan: string): string[] {
  const withoutComments = lineSan
    .replace(/\{[^}]*\}/g, " ")
    .replace(/\([^)]*\)/g, " ");

  const tokens: string[] = [];
  for (const raw of withoutComments.split(/\s+/)) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    if (RESULT_TOKENS.has(trimmed)) continue;
    if (/^\$\d+$/.test(trimmed)) continue;
    if (/^\d+\.+$/.test(trimmed) || trimmed === "...") continue;

    let cleaned = trimmed
      .replace(/^\d+\.+/, "")
      .replace(/^\.+/, "")
      .replace(/[!?]+$/g, "");

    if (!cleaned || RESULT_TOKENS.has(cleaned)) continue;

    // Normalize digit-zero castling notation if encountered
    if (/^0-0-0([+#]?)$/.test(cleaned)) {
      cleaned = cleaned.replace(/^0-0-0/, "O-O-O");
    } else if (/^0-0([+#]?)$/.test(cleaned)) {
      cleaned = cleaned.replace(/^0-0/, "O-O");
    }

    tokens.push(cleaned);
  }
  return tokens;
}

/**
 * Reconstructs a navigable `TreeState` starting from the initial chess position by
 * replaying `lineSan` with `chessops`, positioned on the final move of the line.
 * Falls back cleanly to a root tree on `fallbackFen` (or `INITIAL_FEN`) if `lineSan`
 * is empty or cannot be legally parsed from the initial position.
 */
export function buildTreeFromLineSan(
  lineSan: string,
  fallbackFen: string,
): TreeState {
  const trimmedFallback = fallbackFen?.trim() ?? "";
  const [fallbackPos] = trimmedFallback ? positionFromFen(trimmedFallback) : [null];
  const safeFallbackFen = fallbackPos ? trimmedFallback : INITIAL_FEN;

  const tokens = tokenizeSanLine(lineSan ?? "");
  if (tokens.length === 0) {
    return defaultTree(safeFallbackFen);
  }

  const [pos] = positionFromFen(INITIAL_FEN);
  if (!pos) {
    return defaultTree(safeFallbackFen);
  }

  const tree = defaultTree(INITIAL_FEN);
  let currentNode = tree.root;
  const path: number[] = [];

  for (const token of tokens) {
    const move = parseSan(pos, token);
    if (!move || !pos.isLegal(move)) {
      return defaultTree(safeFallbackFen);
    }
    const canonicalSan = makeSan(pos, move);
    pos.play(move);
    const nextFen = makeFen(pos.toSetup());
    const nextNode = createNode({
      fen: nextFen,
      move,
      san: canonicalSan,
      halfMoves: currentNode.halfMoves + 1,
    });
    currentNode.children.push(nextNode);
    currentNode = nextNode;
    path.push(0);
  }

  tree.position = path;
  return tree;
}

/**
 * Opens an opening repertoire line / position in a new `en-croissant` analysis tab
 * oriented for `playerColor`, injects optional Chessground shapes on the target node,
 * and navigates to `/`.
 */
export async function openRepertoireLineInBoardTab({
  lineSan,
  fen,
  playerColor,
  playerName,
  openingEco,
  openingName,
  shapes,
  comment,
  setTabs,
  setActiveTab,
  navigateToBoard,
}: {
  lineSan: string;
  fen: string;
  playerColor: string;
  playerName?: string | null;
  openingEco?: string | null;
  openingName?: string | null;
  shapes?: DrawShape[];
  comment?: string;
  setTabs: Dispatch<SetStateAction<Tab[]>>;
  setActiveTab: Dispatch<SetStateAction<string | null>>;
  navigateToBoard: () => void | Promise<void>;
}): Promise<string> {
  const orientation: "white" | "black" =
    playerColor.trim().toLowerCase() === "black" ? "black" : "white";
  const tree = buildTreeFromLineSan(lineSan, fen);
  const displayPlayer = playerName?.trim() || (orientation === "white" ? "Blancs" : "Noirs");

  tree.headers = {
    ...tree.headers,
    fen: tree.root.fen,
    orientation,
    white: orientation === "white" ? displayPlayer : "Adversaire",
    black: orientation === "black" ? displayPlayer : "Adversaire",
    eco: openingEco ?? undefined,
    event: openingName || "Répertoire Coach",
  };

  const targetNode = getNodeAtPath(tree.root, tree.position);
  if (shapes && shapes.length > 0) {
    targetNode.shapes = shapes;
  }
  if (comment?.trim()) {
    targetNode.comment = comment.trim();
  }

  const openingLabel = [openingEco, openingName].filter(Boolean).join(" ").trim();
  const compactLine = lineSan.trim().slice(0, 36);
  const tabName =
    openingLabel || (compactLine ? `Répertoire : ${compactLine}` : "Répertoire Coach");

  const tabId = await createTab({
    tab: {
      name: tabName,
      type: "analysis",
    },
    setTabs,
    setActiveTab,
  });

  sessionStorage.setItem(tabId, JSON.stringify({ version: 0, state: tree }));
  await navigateToBoard();
  return tabId;
}
