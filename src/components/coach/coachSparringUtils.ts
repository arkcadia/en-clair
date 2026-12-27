import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import { parseUci } from "chessops";
import { INITIAL_FEN, makeFen } from "chessops/fen";
import { makeSan } from "chessops/san";
import type { Dispatch, SetStateAction } from "react";
import type {
  EngineOption,
  GoMode,
  SparringSessionSnapshot,
} from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import type { LocalEngine } from "@/utils/engines";
import { createTab, type Tab } from "@/utils/tabs";
import { createNode, defaultTree, type TreeState } from "@/utils/treeReducer";
import { getTagMeta, type LabelMeta } from "./coachUtils";

const SQUARE_RE = /^[a-h][1-8]$/;

export interface FrontendMaiaProfile {
  isMaia: boolean;
  detectedElo: number | null;
  defaultGoMode: GoMode;
  badgeLabel: string | null;
}

export const SPARRING_CATEGORY_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "all", label: "Tous" },
  { value: "convert_advantage", label: "Convertir +2" },
  { value: "defend_pressure", label: "Défendre" },
  { value: "endgame_drill", label: "Finales" },
  { value: "opening_trap", label: "Ouvertures" },
  { value: "bias_focus", label: "Biais ciblé" },
];

export const WATCHABLE_BIAS_KEYS = [
  "hanging_piece",
  "allowed_mate",
  "prophylaxis_failure",
  "impulsive_move",
  "missed_tactic",
  "bad_trade",
  "missed_mate",
] as const;

export const WATCHABLE_BIAS_OPTIONS: Array<{ value: string; label: string }> =
  WATCHABLE_BIAS_KEYS.map((key) => ({
    value: key,
    label: getTagMeta(key).label,
  }));

const CATEGORY_META: Record<string, LabelMeta> = {
  convert_advantage: { label: "Convertir +2", color: "teal" },
  defend_pressure: { label: "Défendre", color: "orange" },
  endgame_drill: { label: "Finales", color: "blue" },
  opening_trap: { label: "Ouvertures", color: "violet" },
  bias_focus: { label: "Biais ciblé", color: "red" },
  free: { label: "Partie libre", color: "gray" },
};

const TERMINATION_LABELS: Record<string, string> = {
  checkmate: "Échec et mat",
  stalemate: "Pat",
  insufficient_material: "Matériel insuffisant",
  fifty_moves: "Règle des 50 coups",
  threefold_repetition: "Triple répétition",
  resign: "Abandon",
  complete_drill: "Drill terminé",
  abort: "Session annulée",
};

function extractMaiaEloFromString(text: string): number | null {
  const match = /maia[-_ ./\\]*(\d{4})(?!\d)/i.exec(text);
  if (!match) return null;
  const elo = Number.parseInt(match[1], 10);
  if (Number.isFinite(elo) && elo >= 1000 && elo <= 2600) {
    return elo;
  }
  return null;
}

/**
 * Detects whether a local engine configured in `en-croissant` is Maia Chess
 * (via engine name, binary path, or `WeightsFile` setting), extracts its Elo band,
 * and recommends `GoMode::Nodes(1)` as required by Maia.
 */
export function detectFrontendMaiaProfile(
  engine: Pick<LocalEngine, "name" | "path" | "settings" | "elo">,
): FrontendMaiaProfile {
  const nameLower = engine.name.toLowerCase();
  const pathLower = engine.path.toLowerCase();
  let isMaia = nameLower.includes("maia") || pathLower.includes("maia");
  let detectedElo =
    extractMaiaEloFromString(engine.name) ?? extractMaiaEloFromString(engine.path);

  for (const setting of engine.settings ?? []) {
    if (setting.value === null || setting.value === undefined) continue;
    const valStr = String(setting.value);
    const valLow = valStr.toLowerCase();
    const keyLow = setting.name.trim().toLowerCase();
    if ((keyLow === "weightsfile" || valLow.includes("maia")) && valLow.includes("maia")) {
      isMaia = true;
      if (detectedElo === null) {
        detectedElo = extractMaiaEloFromString(valStr);
      }
    }
  }

  if (isMaia && detectedElo === null && engine.elo && engine.elo >= 1000 && engine.elo <= 2600) {
    detectedElo = Math.round(engine.elo);
  }

  return {
    isMaia,
    detectedElo,
    defaultGoMode: isMaia ? { t: "Nodes", c: 1 } : { t: "Time", c: 500 },
    badgeLabel: isMaia ? (detectedElo ? `Maia ${detectedElo}` : "Maia") : null,
  };
}

export function extractLocalEngineOptions(
  engine: Pick<LocalEngine, "settings">,
): EngineOption[] {
  if (!engine.settings) return [];
  return engine.settings
    .filter((opt) => opt.value !== null && opt.value !== undefined && opt.name.trim().length > 0)
    .map((opt) => ({
      name: opt.name,
      value: String(opt.value),
    }));
}

export function getSparringCategoryMeta(category: string): LabelMeta {
  return (
    CATEGORY_META[category.trim().toLowerCase()] ?? {
      label: category,
      color: "gray",
    }
  );
}

export function getSparringTerminationLabel(
  termination: string | null | undefined,
): string {
  if (!termination) return "—";
  return TERMINATION_LABELS[termination.trim().toLowerCase()] ?? termination;
}

/**
 * Strict anti-spoiler Chessground shapes for live sparring:
 * - Only emits yellow highlight circles on `pending_warning.focus_squares` when a
 *   safety-net warning is currently active.
 * - Never emits arrows or best-move hints.
 */
export function buildSparringShapes(
  snapshot: Pick<SparringSessionSnapshot, "status" | "pending_warning"> | null,
): DrawShape[] {
  if (
    !snapshot ||
    snapshot.status !== "safety_warning" ||
    !snapshot.pending_warning?.triggered
  ) {
    return [];
  }

  const shapes: DrawShape[] = [];
  const seen = new Set<string>();

  for (const rawSquare of snapshot.pending_warning.focus_squares ?? []) {
    const sq = rawSquare.trim().toLowerCase();
    if (!SQUARE_RE.test(sq) || seen.has(sq)) continue;
    seen.add(sq);
    shapes.push({
      orig: sq as Key,
      brush: "yellow",
    });
  }

  return shapes;
}

/**
 * Reconstructs a navigable `TreeState` starting from `startFen` and replaying
 * `movesUci` (including 5-character promotion moves) via `chessops`.
 */
export function buildSparringReviewTree(
  startFen: string,
  movesUci: string[],
): TreeState {
  const trimmedFen = startFen?.trim() ?? "";
  const [startPos] = trimmedFen ? positionFromFen(trimmedFen) : [null];
  const safeFen = startPos ? trimmedFen : INITIAL_FEN;
  const [pos] = positionFromFen(safeFen);

  const tree = defaultTree(safeFen);
  if (!pos) {
    return tree;
  }

  let currentNode = tree.root;
  const path: number[] = [];

  for (const rawUci of movesUci) {
    const clean = rawUci.trim().toLowerCase();
    if (!clean) continue;
    const move = parseUci(clean);
    if (!move || !pos.isLegal(move)) {
      break;
    }
    const san = makeSan(pos, move);
    pos.play(move);
    const nextFen = makeFen(pos.toSetup());
    const child = createNode({
      fen: nextFen,
      move,
      san,
      halfMoves: currentNode.halfMoves + 1,
    });
    currentNode.children.push(child);
    currentNode = child;
    path.push(0);
  }

  tree.position = path;
  return tree;
}

/**
 * Opens a completed sparring session in a new `BoardAnalysis` tab oriented for
 * `playerColor` and optionally selects the `"coach"` side panel for debriefing.
 */
export async function openSparringGameInBoardTab({
  startFen,
  movesUci,
  playerColor,
  playerName,
  opponentEngineName,
  scenarioTitle,
  result,
  setTabs,
  setActiveTab,
  navigateToBoard,
  onSelectCoachPanel,
}: {
  startFen: string;
  movesUci: string[];
  playerColor: string;
  playerName?: string | null;
  opponentEngineName: string;
  scenarioTitle: string;
  result?: string | null;
  setTabs: Dispatch<SetStateAction<Tab[]>>;
  setActiveTab: Dispatch<SetStateAction<string | null>>;
  navigateToBoard: () => void | Promise<void>;
  onSelectCoachPanel?: (tabId: string) => void;
}): Promise<string> {
  const orientation: "white" | "black" =
    playerColor.trim().toLowerCase() === "black" ? "black" : "white";
  const tree = buildSparringReviewTree(startFen, movesUci);
  const displayPlayer = playerName?.trim() || (orientation === "white" ? "Blancs" : "Noirs");
  const outcome =
    result === "win"
      ? orientation === "white"
        ? "1-0"
        : "0-1"
      : result === "loss"
        ? orientation === "white"
          ? "0-1"
          : "1-0"
        : result === "draw"
          ? "1/2-1/2"
          : "*";

  tree.headers = {
    ...tree.headers,
    fen: tree.root.fen,
    orientation,
    white: orientation === "white" ? displayPlayer : opponentEngineName,
    black: orientation === "black" ? displayPlayer : opponentEngineName,
    event: scenarioTitle || "Sparring Coach",
    result: outcome,
  };

  const tabName = `Sparring : ${scenarioTitle.slice(0, 34) || opponentEngineName}`;
  const tabId = await createTab({
    tab: {
      name: tabName,
      type: "analysis",
    },
    setTabs,
    setActiveTab,
  });

  sessionStorage.setItem(tabId, JSON.stringify({ version: 0, state: tree }));
  onSelectCoachPanel?.(tabId);
  await navigateToBoard();
  return tabId;
}
