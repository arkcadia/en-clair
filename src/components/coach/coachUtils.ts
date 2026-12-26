import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import type { MantineColor } from "@mantine/core";
import { parseUci } from "chessops";
import { makeFen } from "chessops/fen";
import { makeSan } from "chessops/san";
import type { Dispatch, SetStateAction } from "react";
import {
  commands,
  type CriticalMomentItem,
  type NormalizedGame,
  type Sides,
} from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import { createTab, genID, type Tab } from "@/utils/tabs";
import {
  countMainPly,
  createNode,
  defaultTree,
  findFen,
  getNodeAtPath,
  type TreeNode,
  type TreeState,
} from "@/utils/treeReducer";
import type { CoachBoardPreferredMode, CoachTabMomentLink } from "./coachBoardContext";

const UCI_PATTERN = /^([a-h][1-8])([a-h][1-8])[qrbn]?$/i;

export interface LabelMeta {
  label: string;
  color: MantineColor;
}

const TAG_META: Record<string, LabelMeta> = {
  hanging_piece: { label: "Pièce en prise", color: "red" },
  missed_tactic: { label: "Tactique manquée", color: "orange" },
  prophylaxis_failure: { label: "Défaut de prophylaxie", color: "yellow" },
  bad_trade: { label: "Mauvais échange", color: "amber" },
  allowed_mate: { label: "Mat autorisé", color: "red" },
  missed_mate: { label: "Mat manqué", color: "grape" },
  time_trouble: { label: "Zeitnot", color: "pink" },
  impulsive_move: { label: "Coup impulsif", color: "violet" },
  overthinking_error: { label: "Sur-réflexion", color: "indigo" },
  endgame_pawn: { label: "Finale de pions", color: "teal" },
  endgame_rook: { label: "Finale de tours", color: "cyan" },
  endgame_minor: { label: "Finale de pièces mineures", color: "blue" },
  endgame_queen: { label: "Finale de dames", color: "indigo" },
  endgame_heavy_or_mixed: { label: "Finale mixte", color: "teal" },
};

const PHASE_META: Record<string, LabelMeta> = {
  opening: { label: "Ouverture", color: "blue" },
  middlegame: { label: "Milieu de jeu", color: "violet" },
  endgame: { label: "Finale", color: "teal" },
};

const SEVERITY_META: Record<string, LabelMeta> = {
  blunder: { label: "Gaffe", color: "red" },
  mistake: { label: "Erreur", color: "orange" },
  inaccuracy: { label: "Imprécision", color: "yellow" },
  missed_win: { label: "Gain manqué", color: "grape" },
};

const CATEGORY_META: Record<string, LabelMeta> = {
  tactics: { label: "Tactique", color: "red" },
  time: { label: "Gestion du temps", color: "pink" },
  psychology: { label: "Psychologie", color: "violet" },
  opening: { label: "Ouverture", color: "blue" },
  endgame: { label: "Finale", color: "teal" },
};

const TIME_CLASS_LABELS: Record<string, string> = {
  bullet: "Bullet",
  blitz: "Blitz",
  rapid: "Rapide",
  classical: "Classique",
  correspondence: "Correspondance",
  unknown: "Inconnue",
};

const RESULT_META: Record<string, LabelMeta> = {
  win: { label: "Victoire", color: "teal" },
  loss: { label: "Défaite", color: "red" },
  draw: { label: "Nulle", color: "gray" },
  unknown: { label: "Inconnu", color: "gray" },
};

export function getTagMeta(tag: string): LabelMeta {
  const key = tag.trim().toLowerCase();
  const known = TAG_META[key];
  if (known) {
    // Mantine v9 default palette does not include "amber"; normalize to "orange".
    return {
      label: known.label,
      color: known.color === "amber" ? "orange" : known.color,
    };
  }
  const fallback = key
    .split("_")
    .filter(Boolean)
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join(" ");
  return { label: fallback || tag, color: "gray" };
}

export function getPhaseMeta(phase: string): LabelMeta {
  return PHASE_META[phase.trim().toLowerCase()] ?? { label: phase, color: "gray" };
}

export function getSeverityMeta(severity: string): LabelMeta {
  return SEVERITY_META[severity.trim().toLowerCase()] ?? { label: severity, color: "gray" };
}

export function getCategoryMeta(category: string): LabelMeta {
  return CATEGORY_META[category.trim().toLowerCase()] ?? { label: category, color: "gray" };
}

export function getTimeClassLabel(timeClass: string): string {
  return TIME_CLASS_LABELS[timeClass.trim().toLowerCase()] ?? timeClass;
}

export function getResultMeta(result: string): LabelMeta {
  return RESULT_META[result.trim().toLowerCase()] ?? RESULT_META.unknown;
}

/**
 * Formats a normalized centipawn score from the tracked player's perspective.
 * Mate sentinel values (|cp| >= 950) are displayed as "+M" / "-M".
 */
export function formatCoachScoreCp(cp: number): string {
  if (!Number.isFinite(cp)) return "0.00";
  if (cp >= 950) return "+M";
  if (cp <= -950) return "-M";
  if (cp === 0) return "0.00";
  const pawns = Math.abs(cp) / 100;
  const sign = cp > 0 ? "+" : "-";
  return `${sign}${pawns.toFixed(2)}`;
}

export function formatMoveNumber(ply: number): string {
  const clamped = Math.max(1, Math.floor(ply));
  const fullMove = Math.floor((clamped + 1) / 2);
  return clamped % 2 === 1 ? `${fullMove}.` : `${fullMove}...`;
}

export function formatClockSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "—";
  }
  const clamped = Math.max(0, seconds);
  if (clamped < 60) {
    return clamped < 10 ? `${clamped.toFixed(1)}s` : `${Math.round(clamped)}s`;
  }
  const totalSec = Math.round(clamped);
  const hours = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatMoveTimeSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "—";
  }
  const clamped = Math.max(0, seconds);
  if (clamped < 60) {
    return `${clamped.toFixed(1)}s`;
  }
  const mins = Math.floor(clamped / 60);
  const rem = Math.round(clamped % 60);
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
}

export function formatCoachDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso.trim());
  if (!match) return iso;
  return `${match[3]}/${match[2]}/${match[1]}`;
}

export function formatSourceDbName(dbPath: string): string {
  const normalized = dbPath.replace(/\\/g, "/");
  const base = normalized.split("/").pop() ?? dbPath;
  return base.replace(/\.(duckdb|db3)$/i, "");
}

export function parseUciSquares(uci: string): { orig: Key; dest: Key } | null {
  const trimmed = uci.trim();
  const match = UCI_PATTERN.exec(trimmed);
  if (!match) return null;
  return {
    orig: match[1].toLowerCase() as Key,
    dest: match[2].toLowerCase() as Key,
  };
}

/**
 * Builds Chessground arrows for a critical moment:
 * - Red arrow for the move actually played (`played_uci`)
 * - Green arrow for the engine's best move (`best_uci`)
 * Supports 5-character promotion UCI strings (e.g. "e7e8q").
 */
export function buildMomentShapes(
  moment: Pick<CriticalMomentItem, "played_uci" | "best_uci">,
): DrawShape[] {
  const shapes: DrawShape[] = [];
  const played = parseUciSquares(moment.played_uci);
  const best = parseUciSquares(moment.best_uci);

  if (played) {
    shapes.push({
      orig: played.orig,
      dest: played.dest,
      brush: "red",
    });
  }

  if (best) {
    shapes.push({
      orig: best.orig,
      dest: best.dest,
      brush: "green",
    });
  }

  return shapes;
}

function fenPlacementKey(fen: string): string {
  return fen.trim().split(/\s+/).slice(0, 4).join(" ");
}

function findPathMatchingFen(root: TreeNode, targetFen: string): number[] | null {
  const exact = findFen(targetFen, root);
  if (exact.length > 0 || root.fen === targetFen) {
    return exact;
  }
  const targetKey = fenPlacementKey(targetFen);
  const stack: Array<{ path: number[]; node: TreeNode }> = [{ path: [], node: root }];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (fenPlacementKey(current.node.fen) === targetKey) {
      return current.path;
    }
    for (let i = current.node.children.length - 1; i >= 0; i--) {
      stack.push({
        path: [...current.path, i],
        node: current.node.children[i],
      });
    }
  }
  return null;
}

function appendUciSequence(rootNode: TreeNode, uciMoves: string[]): void {
  const [pos] = positionFromFen(rootNode.fen);
  if (!pos) return;

  let currentNode = rootNode;
  let currentPos = pos.clone();

  for (const rawUci of uciMoves) {
    const move = parseUci(rawUci.trim());
    if (!move || !currentPos.isLegal(move)) {
      break;
    }
    const san = makeSan(currentPos, move);
    currentPos.play(move);
    const nextFen = makeFen(currentPos.toSetup());

    const existing = currentNode.children.find((child) => child.san === san);
    if (existing) {
      currentNode = existing;
    } else {
      const nextNode = createNode({
        fen: nextFen,
        move,
        san,
        halfMoves: currentNode.halfMoves + 1,
      });
      currentNode.children.push(nextNode);
      currentNode = nextNode;
    }
  }
}

export function buildFallbackMomentTree(
  moment: CriticalMomentItem,
  mode: "explain" | "socratic" = "explain",
): TreeState {
  const orientation: "white" | "black" =
    moment.player_color.toLowerCase() === "black" ? "black" : "white";
  const tree = defaultTree(moment.fen_before);
  tree.headers = {
    ...tree.headers,
    fen: moment.fen_before,
    white: orientation === "white" ? moment.player_name : (moment.opponent_name ?? "White"),
    black: orientation === "black" ? moment.player_name : (moment.opponent_name ?? "Black"),
    eco: moment.opening_eco ?? undefined,
    time_control: moment.time_control ?? undefined,
    date: moment.played_at ? moment.played_at.slice(0, 10).replace(/-/g, ".") : undefined,
    orientation,
  };

  if (mode === "socratic") {
    // Strict anti-spoiler: no arrows, no best_san in comment, no pre-populated variations.
    tree.root.shapes = [];
    tree.root.comment = "";
    return tree;
  }

  tree.root.shapes = buildMomentShapes(moment);
  tree.root.comment = `Coach: joué ${moment.played_san}, meilleur coup ${moment.best_san} (-${moment.win_chance_loss.toFixed(1)}% WC)`;

  if (moment.played_uci.trim()) {
    appendUciSequence(tree.root, [moment.played_uci]);
  }
  const pvMoves = moment.best_pv_uci
    .split(/\s+/)
    .map((m) => m.trim())
    .filter(Boolean);
  const bestLine = pvMoves.length > 0 ? pvMoves : moment.best_uci.trim() ? [moment.best_uci] : [];
  if (bestLine.length > 0) {
    appendUciSequence(tree.root, bestLine);
  }

  return tree;
}

async function fetchSourceGame(moment: CriticalMomentItem): Promise<NormalizedGame | null> {
  if (!moment.source_db) return null;

  const sides: Sides =
    moment.player_color.toLowerCase() === "black" ? "BlackWhite" : "WhiteBlack";
  const dateFilter = moment.played_at
    ? moment.played_at.slice(0, 10).replace(/-/g, ".")
    : undefined;

  const attempts = [
    {
      player1: moment.player_name,
      player2: moment.opponent_name ?? undefined,
      sides,
      start_date: dateFilter,
      end_date: dateFilter,
      options: {
        skipCount: true,
        page: 1,
        pageSize: 50,
        sort: "id" as const,
        direction: "desc" as const,
      },
    },
    ...(dateFilter
      ? [
          {
            start_date: dateFilter,
            end_date: dateFilter,
            options: {
              skipCount: true,
              page: 1,
              pageSize: 100,
              sort: "id" as const,
              direction: "desc" as const,
            },
          },
        ]
      : []),
    {
      player1: moment.player_name,
      sides,
      options: {
        skipCount: true,
        page: 1,
        pageSize: 100,
        sort: "id" as const,
        direction: "desc" as const,
      },
    },
  ];

  for (const query of attempts) {
    try {
      const res = await commands.getGames(moment.source_db, query);
      if (res.status === "ok") {
        const match = res.data.data.find((game) => game.id === moment.source_game_id);
        if (match) {
          return match;
        }
      }
    } catch {
      // Fall through to next lookup strategy or FEN fallback
    }
  }

  return null;
}

function prepareStoredMomentTab(
  tabId: string,
  moment: CriticalMomentItem,
  mode: "explain" | "socratic",
): void {
  try {
    const raw = sessionStorage.getItem(tabId);
    if (!raw) return;
    const parsed = JSON.parse(raw) as { version?: number; state?: TreeState };
    if (!parsed?.state?.root) return;

    const tree = parsed.state;
    const maxMainPly = countMainPly(tree.root);
    const desiredPlyIndex = Math.max(0, Math.min(moment.ply - 1, maxMainPly));
    let targetPath = Array<number>(desiredPlyIndex).fill(0);

    const candidateNode = getNodeAtPath(tree.root, targetPath);
    if (fenPlacementKey(candidateNode.fen) !== fenPlacementKey(moment.fen_before)) {
      const matchedPath = findPathMatchingFen(tree.root, moment.fen_before);
      if (matchedPath) {
        targetPath = matchedPath;
      }
    }

    tree.position = targetPath;
    const targetNode = getNodeAtPath(tree.root, targetPath);
    targetNode.shapes = mode === "socratic" ? [] : buildMomentShapes(moment);

    sessionStorage.setItem(tabId, JSON.stringify({ version: parsed.version ?? 0, state: tree }));
  } catch {
    // Non-fatal: tab still opens cleanly at the requested position
  }
}

export async function openCriticalMomentInBoardTab({
  moment,
  setTabs,
  setActiveTab,
  navigateToBoard,
  mode = "explain",
  onLinkTab,
  onSelectCoachPanel,
}: {
  moment: CriticalMomentItem;
  setTabs: Dispatch<SetStateAction<Tab[]>>;
  setActiveTab: Dispatch<SetStateAction<string | null>>;
  navigateToBoard: () => void | Promise<void>;
  mode?: "explain" | "socratic";
  onLinkTab?: (tabId: string, link: CoachTabMomentLink) => void;
  onSelectCoachPanel?: (tabId: string) => void;
}): Promise<{ openedFullGame: boolean; tabId: string }> {
  const orientation: "white" | "black" =
    moment.player_color.toLowerCase() === "black" ? "black" : "white";
  const targetPosition = Array<number>(Math.max(0, moment.ply - 1)).fill(0);
  const preferredMode: CoachBoardPreferredMode =
    mode === "socratic" ? "socratic_hint" : "explain";

  const sourceGame = await fetchSourceGame(moment);
  if (sourceGame) {
    const tabId = await createTab({
      tab: {
        name: `${sourceGame.white} - ${sourceGame.black}`,
        type: "analysis",
      },
      setTabs,
      setActiveTab,
      pgn: sourceGame.moves,
      headers: {
        ...sourceGame,
        orientation,
      },
      gameOrigin: {
        kind: "database",
        database: moment.source_db,
        gameId: sourceGame.id,
      },
      position: targetPosition,
    });

    prepareStoredMomentTab(tabId, moment, mode);
    onLinkTab?.(tabId, { moment, preferredMode });
    onSelectCoachPanel?.(tabId);
    await navigateToBoard();
    return { openedFullGame: true, tabId };
  }

  // Fallback when the source database or game is no longer available
  const fallbackTree = buildFallbackMomentTree(moment, mode);
  const tabId = genID();
  sessionStorage.setItem(tabId, JSON.stringify({ version: 0, state: fallbackTree }));

  const tabName = `${fallbackTree.headers.white || "Blancs"} - ${fallbackTree.headers.black || "Noirs"} (${formatMoveNumber(moment.ply)})`;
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
  onLinkTab?.(tabId, { moment, preferredMode });
  onSelectCoachPanel?.(tabId);
  await navigateToBoard();
  return { openedFullGame: false, tabId };
}
