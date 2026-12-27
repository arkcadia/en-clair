import type { DrawShape } from "@lichess-org/chessground/draw";
import {
  ActionIcon,
  Alert,
  Badge,
  Box,
  Button,
  Collapse,
  Divider,
  Group,
  Loader,
  Paper,
  ScrollArea,
  SegmentedControl,
  Stack,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconArrowRight,
  IconArrowsDiff,
  IconBulb,
  IconCheck,
  IconChevronDown,
  IconChevronRight,
  IconCircleDot,
  IconCpu,
  IconEraser,
  IconEye,
  IconInfoCircle,
  IconLock,
  IconMessagePlus,
  IconRefresh,
  IconSparkles,
  IconTargetArrow,
} from "@tabler/icons-react";
import { Channel } from "@tauri-apps/api/core";
import { isNormal, makeSquare, makeUci, type Move } from "chessops";
import { parseSan } from "chessops/san";
import { type Atom, atom, useAtom, useAtomValue, useSetAtom } from "jotai";
import { useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "zustand";
import {
  type BestMoves,
  type CoachExplanationResult,
  type ConceptArrow,
  type CriticalMomentItem,
  commands,
  type EngineOption,
  type GameReviewProgress,
  type MoveComparisonConcepts,
  type PieceVulnerability,
  type TacticalMotif,
} from "@/bindings";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import {
  activeTabAtom,
  currentTabAtom,
  engineMovesFamily,
  enginesAtom,
  sessionsAtom,
} from "@/state/atoms";
import { getVariationLine } from "@/utils/chess";
import { positionFromFen } from "@/utils/chessops";
import type { Engine, LocalEngine } from "@/utils/engines";
import { getNodeAtPath, type TreeNode } from "@/utils/treeReducer";
import { unwrap } from "@/utils/unwrap";
import {
  buildExplanationShapes,
  coachTabMomentsAtom,
  resolveBoardCoachContext,
} from "./coachBoardContext";
import { CoachMarkdown } from "./CoachMarkdown";
import { CoachReviewReportCard } from "./CoachReviewReportCard";
import {
  coachAutoImportedSigAtom,
  coachBoardOverrideAtom,
  coachPanelViewByTabAtom,
  coachReviewOverlayShapesAtom,
  coachReviewReportsAtom,
  coachReviewScreenAtom,
  makeNativeAnalysisKey,
  nativeAnalysisReportsAtom,
  resolvePrecomputedReviewSource,
} from "./coachReviewState";
import { CoachReviewWalkthrough } from "./CoachReviewWalkthrough";
import {
  formatCoachScoreCp,
  formatMoveNumber,
  getPhaseMeta,
  getSeverityMeta,
  getTagMeta,
  parseUciSquares,
} from "./coachUtils";

type CoachPanelView = "review" | "position";
type ReviewScreen = "report" | "walkthrough";
type ReviewTone = "classic" | "direct" | "socratic";
type CoachExplainMode = "explain" | "socratic_hint" | "compare_plans";
type SocraticLevel = 1 | 2 | 3;

function buildReviewEngineOptions(engine: LocalEngine): EngineOption[] {
  if (!engine.settings) return [];
  return engine.settings
    .filter(
      (opt) =>
        opt.value !== null && opt.value !== undefined && opt.name.toLowerCase() !== "multipv",
    )
    .map((opt) => ({
      name: opt.name,
      value: String(opt.value),
    }));
}

function moveToStandardUci(fen: string, move: Move): string {
  const rawUci = makeUci(move);
  if (!isNormal(move)) return rawUci;
  const [pos] = positionFromFen(fen);
  if (!pos) return rawUci;
  const fromPiece = pos.board.get(move.from);
  const toPiece = pos.board.get(move.to);
  if (fromPiece?.role === "king" && toPiece?.role === "rook" && fromPiece.color === toPiece.color) {
    const fromSq = makeSquare(move.from);
    const toSq = makeSquare(move.to);
    if (fromSq === "e1" && toSq === "h1") return "e1g1";
    if (fromSq === "e1" && toSq === "a1") return "e1c1";
    if (fromSq === "e8" && toSq === "h8") return "e8g8";
    if (fromSq === "e8" && toSq === "a8") return "e8c8";
  }
  return rawUci;
}

function extractMainlineMovesUci(root: TreeNode): string[] {
  const result: string[] = [];
  let parent = root;
  let child = root.children[0];
  while (child) {
    let move: Move | null = child.move ?? null;
    if (!move && child.san) {
      const [pos] = positionFromFen(parent.fen);
      if (pos) {
        move = parseSan(pos, child.san.trim()) ?? null;
      }
    }
    if (!move) break;
    result.push(moveToStandardUci(parent.fen, move));
    parent = child;
    child = child.children[0];
  }
  return result;
}

const DELTA_CATEGORY_META: Record<string, { label: string; color: string }> = {
  tactics: { label: "Tactique", color: "red" },
  material: { label: "Matériel", color: "orange" },
  king_safety: { label: "Sécurité du roi", color: "grape" },
  pawn_structure: { label: "Structure de pions", color: "teal" },
  activity: { label: "Activité", color: "blue" },
  defense: { label: "Défense", color: "yellow" },
  checkmate: { label: "Mat", color: "red" },
};

const PIECE_LABELS: Record<string, string> = {
  pawn: "Pion",
  knight: "Cavalier",
  bishop: "Fou",
  rook: "Tour",
  queen: "Dame",
  king: "Roi",
};

const VULNERABILITY_STATUS_META: Record<string, { label: string; color: string }> = {
  hanging: { label: "En prise", color: "red" },
  undefended: { label: "Sans défense", color: "orange" },
  under_defended: { label: "Sous-défendu", color: "yellow" },
};

function formatPieceName(piece: string): string {
  return PIECE_LABELS[piece.trim().toLowerCase()] ?? piece;
}

function formatColorName(color: string): string {
  const c = color.trim().toLowerCase();
  if (c === "white") return "Blancs";
  if (c === "black") return "Noirs";
  return color;
}

function getDeltaCategoryMeta(category: string): { label: string; color: string } {
  const key = category.trim().toLowerCase();
  const known = DELTA_CATEGORY_META[key];
  if (known) return known;
  const fallback = key
    .split("_")
    .filter(Boolean)
    .map((p) => p[0].toUpperCase() + p.slice(1))
    .join(" ");
  return { label: fallback || category, color: "gray" };
}

function getDeltaPolarityMeta(polarity: string): { label: string; color: string } {
  const key = polarity.trim().toLowerCase();
  if (key === "negative" || key === "loss" || key === "worse" || key === "risk") {
    return { label: "Négatif", color: "red" };
  }
  if (key === "positive" || key === "gain" || key === "better" || key === "advantage") {
    return { label: "Positif", color: "teal" };
  }
  return { label: "Neutre", color: "gray" };
}

function getVulnerabilityStatusMeta(status: string): { label: string; color: string } {
  const key = status.trim().toLowerCase();
  return VULNERABILITY_STATUS_META[key] ?? { label: status, color: "gray" };
}

function formatTacticalMotif(motif: TacticalMotif): { badge: string; color: string; text: string } {
  switch (motif.kind) {
    case "absolute_pin":
      return {
        badge: "Clouage absolu",
        color: "red",
        text: `${formatPieceName(motif.pinner_piece)} (${motif.pinner_square}) cloue ${formatPieceName(motif.pinned_piece)} (${motif.pinned_square}) sur le roi (${motif.target_square})`,
      };
    case "relative_pin":
      return {
        badge: "Clouage relatif",
        color: "orange",
        text: `${formatPieceName(motif.pinner_piece)} (${motif.pinner_square}) cloue ${formatPieceName(motif.pinned_piece)} (${motif.pinned_square}) devant ${formatPieceName(motif.target_piece)} (${motif.target_square})`,
      };
    case "fork":
      return {
        badge: "Fourchette",
        color: "grape",
        text: `${formatPieceName(motif.attacker_piece)} (${motif.attacker_square}) menace ${motif.target_squares.join(", ")}`,
      };
    case "overloaded_defender":
      return {
        badge: "Défenseur surchargé",
        color: "yellow",
        text: `${formatPieceName(motif.defender_piece)} (${motif.defender_square}) doit défendre ${motif.defended_squares.join(", ")}`,
      };
  }
}

function pickDeepestEngineMoves(
  get: <T>(target: Atom<T>) => T,
  tab: string | null,
  engines: Engine[] | undefined,
  keys: string[],
): BestMoves[] | null {
  if (!tab || !engines || engines.length === 0 || keys.length === 0) {
    return null;
  }

  let best: BestMoves[] | null = null;
  let bestDepth = -1;

  for (const engine of engines) {
    if (!engine.loaded) continue;
    const engineMap = get(engineMovesFamily({ tab, engine: engine.id }));
    let candidate: BestMoves[] | undefined;
    for (const key of keys) {
      const found = engineMap.get(key);
      if (found && found.length > 0 && found.some((line) => line.uciMoves.length > 0)) {
        candidate = found;
        break;
      }
    }
    if (!candidate) continue;

    const depth = candidate.reduce((max, line) => Math.max(max, line.depth), -1);
    if (depth > bestDepth) {
      bestDepth = depth;
      best = candidate;
    }
  }

  return best;
}

/**
 * TreeStore's `setShapes` clears all shapes on `[]`, and toggles/adds only `shapes[0]`
 * when given a non-empty array. Clearing first then applying each unique shape ensures
 * every arrow and highlight circle renders cleanly on the board.
 */
function applyBoardShapes(setShapes: (shapes: DrawShape[]) => void, shapes: DrawShape[]): void {
  setShapes([]);
  const seen = new Set<string>();
  for (const shape of shapes) {
    const dedupeKey = `${shape.orig}:${shape.dest ?? ""}`;
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);
    setShapes([shape]);
  }
}

function buildCachedMomentExplanation(moment: CriticalMomentItem): CoachExplanationResult | null {
  const cachedMd = moment.explanation_md?.trim();
  if (!cachedMd) return null;

  const arrows: ConceptArrow[] = [];
  const best = parseUciSquares(moment.best_uci);
  const played = parseUciSquares(moment.played_uci);

  if (best) {
    arrows.push({ from: best.orig, to: best.dest, color: "green" });
  }
  if (played && (!best || played.orig !== best.orig || played.dest !== best.dest)) {
    arrows.push({ from: played.orig, to: played.dest, color: "red" });
  }

  return {
    mode: "explain",
    hint_level: null,
    explanation_md: cachedMd,
    provider_used: "cache",
    model_used: "coach.duckdb",
    from_cache: true,
    used_fallback: false,
    repaired: false,
    grounding_warnings: [],
    highlight_squares: [],
    arrows,
  };
}

function renderVulnerabilityList(title: string, items: PieceVulnerability[]) {
  if (items.length === 0) return null;
  return (
    <Stack gap={4}>
      <Text size="xs" fw={600} c="dimmed">
        {title}
      </Text>
      {items.map((vuln, idx) => {
        const statusMeta = getVulnerabilityStatusMeta(vuln.status);
        return (
          <Group
            key={`${vuln.color}-${vuln.square}-${vuln.status}-${idx}`}
            gap={6}
            wrap="wrap"
            align="center"
          >
            <Badge size="xs" variant="light" color={statusMeta.color}>
              {statusMeta.label}
            </Badge>
            <Text size="xs">
              {formatPieceName(vuln.piece)} ({formatColorName(vuln.color)}) en{" "}
              <Text span fw={700} ff="monospace">
                {vuln.square}
              </Text>
            </Text>
            {vuln.attackers.length > 0 && (
              <Text size="xs" c="dimmed">
                · attaqué par {vuln.attackers.join(", ")}
              </Text>
            )}
            {vuln.defenders.length > 0 && (
              <Text size="xs" c="dimmed">
                · défendu par {vuln.defenders.join(", ")}
              </Text>
            )}
          </Group>
        );
      })}
    </Stack>
  );
}

function renderMotifList(title: string, motifs: TacticalMotif[]) {
  if (motifs.length === 0) return null;
  return (
    <Stack gap={4}>
      <Text size="xs" fw={600} c="dimmed">
        {title}
      </Text>
      {motifs.map((motif, idx) => {
        const info = formatTacticalMotif(motif);
        return (
          <Group key={`${motif.kind}-${idx}`} gap={6} wrap="wrap" align="flex-start">
            <Badge size="xs" variant="light" color={info.color}>
              {info.badge}
            </Badge>
            <Text size="xs" style={{ flex: 1 }}>
              {info.text}
            </Text>
          </Group>
        );
      })}
    </Stack>
  );
}

export function CoachBoardPanel() {
  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const position = useStore(store, (s) => s.position);
  const headers = useStore(store, (s) => s.headers);
  const goToMove = useStore(store, (s) => s.goToMove);
  const setShapes = useStore(store, (s) => s.setShapes);
  const setComment = useStore(store, (s) => s.setComment);

  const activeTab = useAtomValue(activeTabAtom);
  const currentTab = useAtomValue(currentTabAtom);
  const engines = useAtomValue(enginesAtom);
  const sessions = useAtomValue(sessionsAtom);
  const tabMoments = useAtomValue(coachTabMomentsAtom);
  const setCoachBoardOverrides = useSetAtom(coachBoardOverrideAtom);
  const setCoachReviewOverlayShapes = useSetAtom(coachReviewOverlayShapesAtom);
  const reviewTabKey = currentTab?.value ?? activeTab ?? "";
  const linkedMoment = reviewTabKey ? (tabMoments[reviewTabKey] ?? null) : null;

  const tabKey = reviewTabKey || "__default__";
  // Strict Socratic anti-spoiler: tabs opened from /coach in Socratic mode MUST default to "position".
  const defaultTopView: CoachPanelView =
    linkedMoment?.preferredMode === "socratic_hint" ? "position" : "review";
  const [viewByTab, setViewByTab] = useAtom(coachPanelViewByTabAtom);
  const activeView: CoachPanelView = viewByTab[tabKey] ?? defaultTopView;

  const clearCoachBoardVisuals = useCallback(
    (targetTabId: string) => {
      if (!targetTabId) return;
      setCoachBoardOverrides((prev) =>
        prev[targetTabId] == null ? prev : { ...prev, [targetTabId]: null },
      );
      setCoachReviewOverlayShapes((prev) =>
        (prev[targetTabId]?.length ?? 0) === 0 ? prev : { ...prev, [targetTabId]: [] },
      );
    },
    [setCoachBoardOverrides, setCoachReviewOverlayShapes],
  );

  useEffect(() => {
    return () => {
      clearCoachBoardVisuals(reviewTabKey);
    };
  }, [reviewTabKey, clearCoachBoardVisuals]);

  const localEngines = useMemo(
    () => (engines ?? []).filter((e): e is LocalEngine => e.type === "local" && Boolean(e.path)),
    [engines],
  );

  const [selectedEngineIdOverride, setSelectedEngineIdOverride] = useState<string | null>(null);
  const selectedEngine = useMemo(() => {
    if (selectedEngineIdOverride) {
      const explicit = localEngines.find((e) => e.id === selectedEngineIdOverride);
      if (explicit) return explicit;
    }
    return localEngines.find((e) => /stockfish/i.test(e.name)) ?? localEngines[0] ?? null;
  }, [localEngines, selectedEngineIdOverride]);
  const selectedEngineId = selectedEngine?.id ?? null;

  const [reviewDepth, setReviewDepth] = useState<number>(14);
  const [reviewTone, setReviewTone] = useState<ReviewTone>("classic");
  const [enableNullMoveThreat, setEnableNullMoveThreat] = useState<boolean>(true);

  const startFen = root.fen;
  const movesUci = useMemo(() => extractMainlineMovesUci(root), [root]);
  const reviewGameKey = `${reviewTabKey}:${startFen}:${movesUci.join(" ")}`;
  const nativeAnalysisReports = useAtomValue(nativeAnalysisReportsAtom);
  const nativeAnalysisKey = useMemo(
    () => makeNativeAnalysisKey(startFen, movesUci),
    [startFen, movesUci],
  );
  const precomputedReviewSource = useMemo(
    () => resolvePrecomputedReviewSource(root, movesUci, nativeAnalysisReports[nativeAnalysisKey]),
    [root, movesUci, nativeAnalysisReports, nativeAnalysisKey],
  );
  const [autoImportedSigByKey, setAutoImportedSigByKey] = useAtom(coachAutoImportedSigAtom);

  const firstVariationIdx = position.findIndex((idx) => idx !== 0);
  const isInVariation = firstVariationIdx !== -1;
  const variationBranchPly = isInVariation ? firstVariationIdx : position.length;
  const currentPly = isInVariation ? 0 : position.length;

  const whiteName = headers.white?.trim() || "Blancs";
  const blackName = headers.black?.trim() || "Noirs";
  const whiteElo =
    typeof headers.white_elo === "number" && Number.isFinite(headers.white_elo)
      ? headers.white_elo
      : null;
  const blackElo =
    typeof headers.black_elo === "number" && Number.isFinite(headers.black_elo)
      ? headers.black_elo
      : null;

  const playerName = useMemo(() => {
    const linkedPlayer = linkedMoment?.moment.player_name?.trim();
    if (linkedPlayer) return linkedPlayer;

    const whiteLower = headers.white?.trim().toLowerCase() ?? "";
    const blackLower = headers.black?.trim().toLowerCase() ?? "";
    if (!whiteLower && !blackLower) return null;

    for (const session of sessions ?? []) {
      const candidates = [session.lichess?.username, session.chessCom?.username, session.player];
      for (const candidate of candidates) {
        const trimmed = candidate?.trim();
        if (!trimmed) continue;
        const lower = trimmed.toLowerCase();
        if (lower === whiteLower || lower === blackLower) {
          return trimmed;
        }
      }
    }
    return null;
  }, [linkedMoment, headers.white, headers.black, sessions]);

  const [reportsByKey, setReportsByKey] = useAtom(coachReviewReportsAtom);
  const [reviewScreenByKey, setReviewScreenByKey] = useAtom(coachReviewScreenAtom);
  const [reviewRunningState, setReviewRunningState] = useState<{
    key: string;
    cancelling: boolean;
  } | null>(null);
  const [reviewProgressState, setReviewProgressState] = useState<{
    key: string;
    progress: GameReviewProgress;
  } | null>(null);
  const [reviewErrorState, setReviewErrorState] = useState<{
    key: string;
    message: string;
  } | null>(null);
  const reviewReqIdRef = useRef(0);

  const activeReport = reportsByKey[reviewGameKey] ?? null;
  const activeReviewScreen: ReviewScreen =
    activeReport !== null ? (reviewScreenByKey[reviewGameKey] ?? "report") : "report";
  const isReviewRunning = reviewRunningState?.key === reviewGameKey;
  const isReviewCancelling = isReviewRunning && reviewRunningState.cancelling;
  const activeReviewProgress =
    reviewProgressState?.key === reviewGameKey ? reviewProgressState.progress : null;
  const activeReviewError =
    reviewErrorState?.key === reviewGameKey ? reviewErrorState.message : null;

  // Automatically reuse an existing native Analysis Report (or already-scored mainline
  // TreeNodes) so switching from the Analysis tab to the Coach tab builds the full
  // Game Review instantaneously without re-running Stockfish.
  useEffect(() => {
    if (activeView !== "review") return;
    if (movesUci.length === 0 || !precomputedReviewSource) return;
    if (reviewRunningState !== null) return;

    const alreadyImportedSig = autoImportedSigByKey[reviewGameKey];
    if (alreadyImportedSig === precomputedReviewSource.signature) return;
    if (activeReport !== null && precomputedReviewSource.source !== "native_report") {
      return;
    }

    const capturedKey = reviewGameKey;
    const capturedSig = precomputedReviewSource.signature;
    const reqId = reviewReqIdRef.current + 1;
    reviewReqIdRef.current = reqId;
    const channel = new Channel<GameReviewProgress>();
    let cancelled = false;

    void commands
      .coachRunGameReview(
        {
          start_fen: startFen,
          moves_uci: movesUci,
          white_name: headers.white?.trim() || null,
          black_name: headers.black?.trim() || null,
          white_elo: whiteElo,
          black_elo: blackElo,
          player_name: playerName,
          engine_path: selectedEngine?.path ?? "",
          engine_name: precomputedReviewSource.engineName,
          engine_options: [],
          go_mode: { t: "Depth", c: Math.max(1, Math.round(precomputedReviewSource.depth)) },
          tone: reviewTone,
          enable_null_move_threat: false,
          force_recompute: true,
          precomputed_evals: precomputedReviewSource.evals,
        },
        channel,
      )
      .then((res) => {
        if (cancelled || reviewReqIdRef.current !== reqId) return;
        const report = unwrap(res);
        setAutoImportedSigByKey((prev) => ({
          ...prev,
          [capturedKey]: capturedSig,
        }));
        setReportsByKey((prev) => ({
          ...prev,
          [capturedKey]: report,
        }));
      })
      .catch(() => {
        // Silent fallback: user can still run Stockfish manually if auto-import fails.
      });

    return () => {
      cancelled = true;
    };
  }, [
    activeView,
    activeReport,
    autoImportedSigByKey,
    setAutoImportedSigByKey,
    setReportsByKey,
    reviewGameKey,
    reviewRunningState,
    precomputedReviewSource,
    startFen,
    movesUci,
    headers.white,
    headers.black,
    whiteElo,
    blackElo,
    playerName,
    selectedEngine?.path,
    reviewTone,
  ]);

  const handleViewChange = (value: string) => {
    const nextView = value as CoachPanelView;
    if (activeView === "review" && nextView === "position") {
      clearCoachBoardVisuals(reviewTabKey);
    }
    setViewByTab((prev) => ({
      ...prev,
      [tabKey]: nextView,
    }));
  };

  const handleGoToPly = useCallback(
    (ply: number) => {
      clearCoachBoardVisuals(reviewTabKey);
      const clamped = Math.max(0, Math.min(Math.trunc(ply), movesUci.length));
      goToMove(Array<number>(clamped).fill(0));
    },
    [reviewTabKey, clearCoachBoardVisuals, goToMove, movesUci.length],
  );

  const handleRunReview = async (forceRecompute: boolean) => {
    if (!selectedEngine || movesUci.length === 0) return;

    const capturedKey = reviewGameKey;
    const reqId = reviewReqIdRef.current + 1;
    reviewReqIdRef.current = reqId;

    setReviewRunningState({ key: capturedKey, cancelling: false });
    setReviewProgressState(null);
    setReviewErrorState(null);

    const channel = new Channel<GameReviewProgress>();
    channel.onmessage = (msg) => {
      if (reviewReqIdRef.current !== reqId) return;
      setReviewProgressState({ key: capturedKey, progress: msg });
    };

    try {
      const report = unwrap(
        await commands.coachRunGameReview(
          {
            start_fen: startFen,
            moves_uci: movesUci,
            white_name: headers.white?.trim() || null,
            black_name: headers.black?.trim() || null,
            white_elo: whiteElo,
            black_elo: blackElo,
            player_name: playerName,
            engine_path: selectedEngine.path,
            engine_name: selectedEngine.name,
            engine_options: buildReviewEngineOptions(selectedEngine),
            go_mode: { t: "Depth", c: Math.max(1, Math.round(reviewDepth)) },
            tone: reviewTone,
            enable_null_move_threat: enableNullMoveThreat,
            force_recompute: forceRecompute,
            precomputed_evals: null,
          },
          channel,
        ),
      );

      if (reviewReqIdRef.current !== reqId) return;
      setReportsByKey((prev) => ({
        ...prev,
        [capturedKey]: report,
      }));
    } catch (err) {
      if (reviewReqIdRef.current !== reqId) return;
      setReviewErrorState({
        key: capturedKey,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (reviewReqIdRef.current === reqId) {
        setReviewRunningState(null);
        setReviewProgressState(null);
      }
    }
  };

  const handleCancelReview = async () => {
    setReviewRunningState((prev) => (prev ? { ...prev, cancelling: true } : prev));
    try {
      await commands.coachCancelGameReview();
    } catch (err) {
      setReviewErrorState({
        key: reviewGameKey,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const handleStartWalkthrough = () => {
    if (!activeReport) return;
    const firstTarget = activeReport.key_move_plies[0] ?? activeReport.plies[0]?.ply ?? 1;
    handleGoToPly(firstTarget);
    setReviewScreenByKey((prev) => ({
      ...prev,
      [reviewGameKey]: "walkthrough",
    }));
  };

  const handleJumpToPly = (ply: number) => {
    handleGoToPly(ply);
    setReviewScreenByKey((prev) => ({
      ...prev,
      [reviewGameKey]: "walkthrough",
    }));
  };

  const handleBackToReport = () => {
    clearCoachBoardVisuals(reviewTabKey);
    setReviewScreenByKey((prev) => ({
      ...prev,
      [reviewGameKey]: "report",
    }));
  };

  const currentNode = useMemo(() => getNodeAtPath(root, position), [root, position]);
  const parentNode = useMemo(
    () => (position.length > 0 ? getNodeAtPath(root, position.slice(0, -1)) : null),
    [root, position],
  );

  const moves = useMemo(() => getVariationLine(root, position), [root, position]);
  const parentMoves = useMemo(
    () => (position.length > 0 ? moves.slice(0, -1) : null),
    [moves, position.length],
  );

  const currentFen = currentNode.fen;
  const parentFen = parentNode?.fen ?? null;

  const liveEngineMovesAtom = useMemo(
    () =>
      atom((get) =>
        pickDeepestEngineMoves(get, get(activeTabAtom), get(enginesAtom), [
          `${root.fen}:${moves.join(",")}`,
          `${currentFen}:`,
          currentFen,
        ]),
      ),
    [root.fen, moves, currentFen],
  );

  const parentLiveEngineMovesAtom = useMemo(
    () =>
      atom((get) => {
        if (parentMoves === null || parentFen === null) return null;
        return pickDeepestEngineMoves(get, get(activeTabAtom), get(enginesAtom), [
          `${root.fen}:${parentMoves.join(",")}`,
          `${parentFen}:`,
          parentFen,
        ]);
      }),
    [root.fen, parentMoves, parentFen],
  );

  const liveEngineMoves = useAtomValue(liveEngineMovesAtom);
  const parentLiveEngineMoves = useAtomValue(parentLiveEngineMovesAtom);

  const context = useMemo(
    () =>
      resolveBoardCoachContext({
        root,
        position,
        linkedMoment,
        liveEngineMoves,
        parentLiveEngineMoves,
      }),
    [root, position, linkedMoment, liveEngineMoves, parentLiveEngineMoves],
  );

  const contextKey =
    context.kind === "moment"
      ? `moment:${activeTab ?? ""}:${context.moment.id}`
      : `position:${activeTab ?? ""}:${position.join(".")}:${currentFen}`;

  const contextKeyRef = useRef(contextKey);
  useEffect(() => {
    contextKeyRef.current = contextKey;
  }, [contextKey]);

  const defaultMode: CoachExplainMode =
    context.kind === "moment" && context.preferredMode === "socratic_hint"
      ? "socratic_hint"
      : "explain";

  const [modeOverride, setModeOverride] = useState<{
    key: string;
    mode: CoachExplainMode;
  } | null>(null);
  const mode: CoachExplainMode = modeOverride?.key === contextKey ? modeOverride.mode : defaultMode;

  const [socraticState, setSocraticState] = useState<{
    key: string;
    hintLevel: SocraticLevel;
    level3Revealed: boolean;
  }>({
    key: "",
    hintLevel: 1,
    level3Revealed: false,
  });
  const hintLevel: SocraticLevel = socraticState.key === contextKey ? socraticState.hintLevel : 1;
  const level3Revealed = socraticState.key === contextKey ? socraticState.level3Revealed : false;

  // CRITICAL ANTI-SPOILER: hide solution, move comparison, evals, tags & deterministic facts
  // throughout Socratic L1–L2 and before Level 3 has actually been revealed.
  const isSpoilerProtected = mode === "socratic_hint" && !(hintLevel === 3 && level3Revealed);

  const [resultsByKey, setResultsByKey] = useState<Record<string, CoachExplanationResult>>({});
  const [explainLoading, setExplainLoading] = useState<{
    key: string;
    hintLevel: SocraticLevel | null;
  } | null>(null);
  const [explainErrorState, setExplainErrorState] = useState<{
    key: string;
    message: string;
  } | null>(null);

  const [conceptsExpandedState, setConceptsExpandedState] = useState<{
    key: string;
    expanded: boolean;
  }>({ key: "", expanded: false });
  const conceptsExpanded =
    !isSpoilerProtected &&
    conceptsExpandedState.key === contextKey &&
    conceptsExpandedState.expanded;

  const [conceptsByKey, setConceptsByKey] = useState<Record<string, MoveComparisonConcepts>>({});
  const [conceptsLoadingKey, setConceptsLoadingKey] = useState<string | null>(null);
  const [conceptsErrorState, setConceptsErrorState] = useState<{
    key: string;
    message: string;
  } | null>(null);

  const explainReqIdRef = useRef(0);
  const conceptsReqIdRef = useRef(0);

  const activeRequestKey =
    mode === "socratic_hint"
      ? `${contextKey}::socratic_hint::${hintLevel}`
      : `${contextKey}::${mode}::0`;

  const cachedMomentResult = useMemo(() => {
    if (context.kind !== "moment" || mode !== "explain") return null;
    return buildCachedMomentExplanation(context.moment);
  }, [context, mode]);

  const activeResult: CoachExplanationResult | null =
    resultsByKey[activeRequestKey] ?? cachedMomentResult;

  const isLoading = explainLoading?.key === contextKey;
  const pendingHintLevel = isLoading ? explainLoading.hintLevel : null;
  const explainError = explainErrorState?.key === contextKey ? explainErrorState.message : null;

  const activeConcepts = conceptsByKey[contextKey] ?? null;
  const conceptsLoading = conceptsLoadingKey === contextKey;
  const conceptsError = conceptsErrorState?.key === contextKey ? conceptsErrorState.message : null;

  const isAlreadyInComment = Boolean(
    activeResult &&
    activeResult.explanation_md.trim().length > 0 &&
    currentNode.comment.trim().includes(activeResult.explanation_md.trim()),
  );

  const handleModeChange = (value: string) => {
    const nextMode = value as CoachExplainMode;
    setModeOverride({ key: contextKey, mode: nextMode });
    setExplainErrorState(null);
    if (nextMode === "socratic_hint") {
      const currentLevel = socraticState.key === contextKey ? socraticState.hintLevel : 1;
      const revealed = socraticState.key === contextKey && socraticState.level3Revealed;
      if (currentLevel !== 3 || !revealed) {
        setShapes([]);
      }
    }
  };

  const runExplanation = async (
    targetMode: CoachExplainMode,
    options?: { hintLevel?: SocraticLevel; forceRegenerate?: boolean; autoApplyShapes?: boolean },
  ) => {
    const targetHintLevel = targetMode === "socratic_hint" ? (options?.hintLevel ?? 1) : null;
    const capturedKey = contextKey;
    const reqKey =
      targetMode === "socratic_hint"
        ? `${capturedKey}::socratic_hint::${targetHintLevel}`
        : `${capturedKey}::${targetMode}::0`;

    const reqId = explainReqIdRef.current + 1;
    explainReqIdRef.current = reqId;

    if (targetMode === "socratic_hint" && targetHintLevel !== null) {
      setSocraticState((prev) => ({
        key: capturedKey,
        hintLevel: targetHintLevel,
        level3Revealed: prev.key === capturedKey ? prev.level3Revealed : false,
      }));
    }

    setExplainLoading({ key: capturedKey, hintLevel: targetHintLevel });
    setExplainErrorState(null);

    try {
      const result =
        context.kind === "moment"
          ? unwrap(
              await commands.coachExplainMoment({
                moment_id: context.moment.id,
                mode: targetMode,
                hint_level: targetHintLevel,
                force_regenerate: Boolean(options?.forceRegenerate),
              }),
            )
          : unwrap(
              await commands.coachExplainPosition({
                concepts_input: context.conceptsInput,
                mode: targetMode,
                hint_level: targetHintLevel,
              }),
            );

      if (explainReqIdRef.current !== reqId || contextKeyRef.current !== capturedKey) {
        return;
      }

      setResultsByKey((prev) => ({
        ...prev,
        [reqKey]: result,
      }));

      if (targetMode === "socratic_hint" && targetHintLevel === 3) {
        setSocraticState({
          key: capturedKey,
          hintLevel: 3,
          level3Revealed: true,
        });
      }

      if (options?.autoApplyShapes) {
        applyBoardShapes(setShapes, buildExplanationShapes(result, targetMode, targetHintLevel));
      }
    } catch (err) {
      if (explainReqIdRef.current !== reqId || contextKeyRef.current !== capturedKey) {
        return;
      }
      setExplainErrorState({
        key: capturedKey,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (explainReqIdRef.current === reqId) {
        setExplainLoading(null);
      }
    }
  };

  const loadDeterministicConcepts = async (forceRefresh = false) => {
    const capturedKey = contextKey;
    if (!forceRefresh && conceptsByKey[capturedKey]) return;

    const reqId = conceptsReqIdRef.current + 1;
    conceptsReqIdRef.current = reqId;
    setConceptsLoadingKey(capturedKey);
    setConceptsErrorState(null);

    try {
      const data =
        context.kind === "moment"
          ? unwrap(await commands.coachGetMomentConcepts(context.moment.id, false))
          : unwrap(await commands.coachExtractPositionConcepts(context.conceptsInput));

      if (conceptsReqIdRef.current !== reqId || contextKeyRef.current !== capturedKey) {
        return;
      }
      setConceptsByKey((prev) => ({
        ...prev,
        [capturedKey]: data,
      }));
    } catch (err) {
      if (conceptsReqIdRef.current !== reqId || contextKeyRef.current !== capturedKey) {
        return;
      }
      setConceptsErrorState({
        key: capturedKey,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (conceptsReqIdRef.current === reqId) {
        setConceptsLoadingKey(null);
      }
    }
  };

  const handleToggleConcepts = () => {
    if (isSpoilerProtected) return;
    const nextExpanded = !conceptsExpanded;
    setConceptsExpandedState({ key: contextKey, expanded: nextExpanded });
    if (nextExpanded && !activeConcepts) {
      void loadDeterministicConcepts(false);
    }
  };

  const handleApplyShapes = () => {
    if (!activeResult) return;
    applyBoardShapes(
      setShapes,
      buildExplanationShapes(activeResult, mode, mode === "socratic_hint" ? hintLevel : null),
    );
  };

  const handleAddToPgnComment = () => {
    if (!activeResult) return;
    const addition = activeResult.explanation_md.trim();
    if (!addition) return;

    const existing = currentNode.comment.trim();
    if (existing.includes(addition)) {
      return;
    }
    setComment(existing ? `${existing}\n\n${addition}` : addition);
  };

  const primaryActionLabel =
    mode === "compare_plans"
      ? "Comparer les plans"
      : context.kind === "position" && !context.hasMove
        ? "Analyser cette position"
        : "Expliquer ce coup";

  return (
    <Box
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        minHeight: 0,
      }}
    >
      <Box px="sm" pt="sm" pb="xs">
        <SegmentedControl
          fullWidth
          size="xs"
          value={activeView}
          onChange={handleViewChange}
          data={[
            { value: "review", label: "Revue guidée" },
            { value: "position", label: "Position & IA" },
          ]}
        />
      </Box>

      <Box style={{ flex: 1, minHeight: 0 }}>
        {activeView === "review" ? (
          activeReport && activeReviewScreen === "walkthrough" ? (
            <CoachReviewWalkthrough
              tabId={reviewTabKey}
              report={activeReport}
              currentPly={currentPly}
              isInVariation={isInVariation}
              variationBranchPly={variationBranchPly}
              onGoToPly={handleGoToPly}
              onBackToReport={handleBackToReport}
            />
          ) : (
            <ScrollArea h="100%" p="sm">
              <CoachReviewReportCard
                report={activeReport}
                running={isReviewRunning}
                cancelling={isReviewCancelling}
                progress={activeReviewProgress}
                error={activeReviewError}
                selectedEngineId={selectedEngineId}
                onSelectEngineId={setSelectedEngineIdOverride}
                depth={reviewDepth}
                onDepthChange={setReviewDepth}
                tone={reviewTone}
                onToneChange={setReviewTone}
                enableNullMoveThreat={enableNullMoveThreat}
                onEnableNullMoveThreatChange={setEnableNullMoveThreat}
                canRun={Boolean(selectedEngine && movesUci.length > 0)}
                movesCount={movesUci.length}
                whiteName={whiteName}
                blackName={blackName}
                onRunReview={(force) => void handleRunReview(force)}
                onCancelReview={() => void handleCancelReview()}
                onStartWalkthrough={handleStartWalkthrough}
                onJumpToPly={handleJumpToPly}
              />
            </ScrollArea>
          )
        ) : (
          <ScrollArea h="100%" p="sm">
            <Stack gap="sm">
              {/* 1. Compact Context Header */}
              <Paper withBorder p="xs" radius="md">
                {context.kind === "moment" ? (
                  <Stack gap={6}>
                    <Group gap={6} wrap="wrap" align="center">
                      <Badge color="blue" variant="light" size="sm">
                        Moment critique · coup {formatMoveNumber(context.moment.ply)}
                      </Badge>
                      <Badge
                        variant="outline"
                        size="xs"
                        color={context.moment.player_color === "black" ? "dark" : "gray"}
                      >
                        {context.moment.player_color === "black" ? "Noirs" : "Blancs"}
                      </Badge>
                      <Badge
                        color={getPhaseMeta(context.moment.phase).color}
                        variant="light"
                        size="xs"
                      >
                        {getPhaseMeta(context.moment.phase).label}
                      </Badge>
                      {!isSpoilerProtected && (
                        <Badge
                          color={getSeverityMeta(context.moment.severity).color}
                          variant="filled"
                          size="xs"
                        >
                          {getSeverityMeta(context.moment.severity).label} (-
                          {context.moment.win_chance_loss.toFixed(1)}% WC)
                        </Badge>
                      )}
                    </Group>

                    {isSpoilerProtected ? (
                      <Group gap={6} wrap="nowrap" align="center">
                        <IconLock size={13} />
                        <Text size="xs" c="dimmed">
                          Mode Socratique : coup joué, meilleur coup, évaluations et tags masqués
                          jusqu&apos;à l&apos;étape 3.
                        </Text>
                      </Group>
                    ) : (
                      <>
                        <Group gap="xs" wrap="wrap" align="center">
                          <Badge color="red" variant="light" size="sm" tt="none">
                            Joué : {context.moment.played_san}
                          </Badge>
                          <IconArrowRight size={13} />
                          <Badge color="teal" variant="light" size="sm" tt="none">
                            Meilleur : {context.moment.best_san}
                          </Badge>
                          <Text size="xs" fw={600} ff="monospace" c="dimmed">
                            {formatCoachScoreCp(context.moment.eval_before_cp)} →{" "}
                            {formatCoachScoreCp(context.moment.eval_after_cp)}
                          </Text>
                        </Group>

                        {context.moment.tactical_tags.length > 0 && (
                          <Group gap={4} wrap="wrap">
                            {context.moment.tactical_tags.map((tag) => {
                              const meta = getTagMeta(tag);
                              return (
                                <Badge key={tag} size="xs" variant="light" color={meta.color}>
                                  {meta.label}
                                </Badge>
                              );
                            })}
                          </Group>
                        )}
                      </>
                    )}
                  </Stack>
                ) : (
                  <Stack gap={6}>
                    <Group gap={6} wrap="wrap" align="center">
                      <Badge color="gray" variant="light" size="sm">
                        Position libre
                      </Badge>
                      {context.hasMove && context.playedSan && (
                        <Badge color="blue" variant="outline" size="xs" tt="none">
                          Coup : {context.playedSan}
                        </Badge>
                      )}
                      {context.hasEngineLine && (
                        <Badge
                          color={context.engineSource === "live_engine" ? "teal" : "violet"}
                          variant="light"
                          size="xs"
                          leftSection={<IconCpu size={11} />}
                        >
                          {context.engineSource === "live_engine"
                            ? "Ligne moteur en direct"
                            : "Ligne variante"}
                        </Badge>
                      )}
                      {!isSpoilerProtected && context.hasEngineLine && context.bestSan && (
                        <Badge color="teal" variant="light" size="xs" tt="none">
                          Réf. : {context.bestSan}
                        </Badge>
                      )}
                    </Group>

                    {!context.hasEngineLine && (
                      <Group gap={6} wrap="nowrap" align="flex-start">
                        <IconInfoCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                        <Text size="xs" c="dimmed">
                          Activez un moteur dans l&apos;onglet{" "}
                          <Text span fw={600}>
                            Analyse
                          </Text>{" "}
                          pour enrichir les explications avec une variante de référence.
                        </Text>
                      </Group>
                    )}
                  </Stack>
                )}
              </Paper>

              {/* 2. Mode Selector */}
              <SegmentedControl
                fullWidth
                size="xs"
                value={mode}
                onChange={handleModeChange}
                data={[
                  { value: "explain", label: "Explication" },
                  { value: "socratic_hint", label: "Socratique" },
                  { value: "compare_plans", label: "Comparer les plans" },
                ]}
              />

              {/* 3. Mode Actions */}
              {mode === "socratic_hint" ? (
                <Paper withBorder p="xs" radius="md">
                  <Stack gap="xs">
                    <Text size="xs" c="dimmed">
                      Indices progressifs sans spoiler : avancez étape par étape.
                    </Text>
                    <Group gap="xs" grow>
                      <Button
                        size="xs"
                        variant={hintLevel === 1 ? "filled" : "light"}
                        color="blue"
                        leftSection={<IconBulb size={14} />}
                        loading={pendingHintLevel === 1}
                        disabled={isLoading && pendingHintLevel !== 1}
                        onClick={() =>
                          void runExplanation("socratic_hint", {
                            hintLevel: 1,
                            autoApplyShapes: true,
                          })
                        }
                      >
                        1. Thème
                      </Button>
                      <Button
                        size="xs"
                        variant={hintLevel === 2 ? "filled" : "light"}
                        color="yellow"
                        leftSection={<IconCircleDot size={14} />}
                        loading={pendingHintLevel === 2}
                        disabled={isLoading && pendingHintLevel !== 2}
                        onClick={() =>
                          void runExplanation("socratic_hint", {
                            hintLevel: 2,
                            autoApplyShapes: true,
                          })
                        }
                      >
                        2. Zone clé (cercles)
                      </Button>
                      <Button
                        size="xs"
                        variant={hintLevel === 3 && level3Revealed ? "filled" : "light"}
                        color="teal"
                        leftSection={<IconTargetArrow size={14} />}
                        loading={pendingHintLevel === 3}
                        disabled={isLoading && pendingHintLevel !== 3}
                        onClick={() =>
                          void runExplanation("socratic_hint", {
                            hintLevel: 3,
                            autoApplyShapes: true,
                          })
                        }
                      >
                        3. Solution (flèches)
                      </Button>
                    </Group>
                  </Stack>
                </Paper>
              ) : (
                <Group gap="xs" wrap="wrap">
                  <Button
                    size="xs"
                    flex={1}
                    leftSection={
                      mode === "compare_plans" ? (
                        <IconArrowsDiff size={14} />
                      ) : (
                        <IconSparkles size={14} />
                      )
                    }
                    loading={isLoading}
                    onClick={() => void runExplanation(mode)}
                  >
                    {primaryActionLabel}
                  </Button>

                  {context.kind === "moment" && activeResult?.from_cache && (
                    <Button
                      size="xs"
                      variant="light"
                      color="gray"
                      leftSection={<IconRefresh size={14} />}
                      loading={isLoading}
                      onClick={() => void runExplanation(mode, { forceRegenerate: true })}
                    >
                      Régénérer
                    </Button>
                  )}
                </Group>
              )}

              {/* Board Visual & PGN Comment Controls */}
              <Group gap="xs" wrap="wrap">
                {activeResult && (
                  <Button
                    size="xs"
                    variant="light"
                    leftSection={<IconEye size={14} />}
                    onClick={handleApplyShapes}
                  >
                    Afficher sur l&apos;échiquier
                  </Button>
                )}
                <Button
                  size="xs"
                  variant="default"
                  leftSection={<IconEraser size={14} />}
                  onClick={() => setShapes([])}
                >
                  Effacer les flèches
                </Button>
                {activeResult && (
                  <Button
                    size="xs"
                    variant="light"
                    color={isAlreadyInComment ? "teal" : "blue"}
                    leftSection={
                      isAlreadyInComment ? <IconCheck size={14} /> : <IconMessagePlus size={14} />
                    }
                    onClick={handleAddToPgnComment}
                  >
                    {isAlreadyInComment ? "Ajouté au PGN" : "Ajouter au commentaire PGN"}
                  </Button>
                )}
              </Group>

              {/* 4. Error Banner */}
              {explainError && (
                <Alert color="red" variant="light" title="Impossible de générer l'explication">
                  <Text size="xs">{explainError}</Text>
                </Alert>
              )}

              {/* 5. Result Zone */}
              {activeResult ? (
                <Stack gap="xs">
                  <Group gap={6} wrap="wrap">
                    <Badge size="xs" variant="light" color="gray" tt="none">
                      {activeResult.provider_used} · {activeResult.model_used}
                    </Badge>
                    {activeResult.from_cache && (
                      <Badge size="xs" variant="light" color="blue">
                        Cache
                      </Badge>
                    )}
                    {activeResult.used_fallback && (
                      <Badge size="xs" variant="light" color="orange">
                        Mode hors-ligne
                      </Badge>
                    )}
                    {activeResult.repaired && (
                      <Badge size="xs" variant="light" color="teal">
                        Auto-réparé
                      </Badge>
                    )}
                  </Group>

                  {activeResult.grounding_warnings.length > 0 && (
                    <Alert
                      color="yellow"
                      variant="light"
                      p="xs"
                      icon={<IconAlertTriangle size={15} />}
                    >
                      <Stack gap={2}>
                        <Text size="xs" fw={600}>
                          Avertissements de vérification ({activeResult.grounding_warnings.length})
                        </Text>
                        {activeResult.grounding_warnings.map((warning, idx) => (
                          <Text key={`${warning}-${idx}`} size="xs">
                            • {warning}
                          </Text>
                        ))}
                      </Stack>
                    </Alert>
                  )}

                  <Paper withBorder p="sm" radius="md">
                    <CoachMarkdown content={activeResult.explanation_md} />
                  </Paper>
                </Stack>
              ) : (
                !isLoading &&
                !explainError && (
                  <Paper withBorder p="sm" radius="md">
                    <Text size="xs" c="dimmed">
                      {mode === "socratic_hint"
                        ? "Cliquez sur « 1. Thème » pour démarrer l'exercice guidé sans spoiler."
                        : mode === "compare_plans"
                          ? "Cliquez sur « Comparer les plans » pour confronter les idées stratégiques de la position."
                          : "Cliquez sur le bouton ci-dessus pour obtenir une explication ancrée sur les faits échiquéens."}
                    </Text>
                  </Paper>
                )
              )}

              {/* 6. Collapsible Deterministic Chess Facts */}
              {isSpoilerProtected ? (
                <Paper withBorder p="xs" radius="md">
                  <Group gap={6} wrap="nowrap" align="center">
                    <IconLock size={14} />
                    <Text size="xs" c="dimmed">
                      Faits échiquéens déterministes masqués en mode Socratique (débloqués à
                      l&apos;étape 3).
                    </Text>
                  </Group>
                </Paper>
              ) : (
                <Paper withBorder p="xs" radius="md">
                  <Group justify="space-between" align="center" wrap="nowrap">
                    <UnstyledButton onClick={handleToggleConcepts} style={{ flex: 1 }}>
                      <Group gap={6} wrap="nowrap">
                        {conceptsExpanded ? (
                          <IconChevronDown size={15} />
                        ) : (
                          <IconChevronRight size={15} />
                        )}
                        <Text size="xs" fw={600}>
                          Faits échiquéens déterministes
                        </Text>
                      </Group>
                    </UnstyledButton>

                    {conceptsExpanded && (
                      <Tooltip label="Actualiser les faits">
                        <ActionIcon
                          size="xs"
                          variant="subtle"
                          color="gray"
                          loading={conceptsLoading}
                          onClick={() => void loadDeterministicConcepts(true)}
                          aria-label="Actualiser les faits échiquéens"
                        >
                          <IconRefresh size={13} />
                        </ActionIcon>
                      </Tooltip>
                    )}
                  </Group>

                  <Collapse expanded={conceptsExpanded}>
                    <Stack gap="xs" pt="xs">
                      <Divider />

                      {conceptsLoading && !activeConcepts ? (
                        <Group gap="xs" py="xs">
                          <Loader size="xs" />
                          <Text size="xs" c="dimmed">
                            Extraction des faits déterministes…
                          </Text>
                        </Group>
                      ) : conceptsError ? (
                        <Alert color="red" variant="light" p="xs">
                          <Text size="xs">{conceptsError}</Text>
                        </Alert>
                      ) : activeConcepts ? (
                        <Stack gap="sm">
                          {/* Deltas */}
                          <Stack gap={6}>
                            <Text size="xs" fw={700}>
                              Différences clés ({activeConcepts.deltas.length})
                            </Text>
                            {activeConcepts.deltas.length === 0 ? (
                              <Text size="xs" c="dimmed">
                                Aucun delta tactique ou structurel majeur détecté.
                              </Text>
                            ) : (
                              activeConcepts.deltas.map((delta, idx) => {
                                const catMeta = getDeltaCategoryMeta(delta.category);
                                const polMeta = getDeltaPolarityMeta(delta.polarity);
                                return (
                                  <Paper key={`${delta.code}-${idx}`} withBorder p={6} radius="sm">
                                    <Stack gap={4}>
                                      <Group gap={4} wrap="wrap">
                                        <Badge size="xs" variant="light" color={catMeta.color}>
                                          {catMeta.label}
                                        </Badge>
                                        <Badge size="xs" variant="dot" color={polMeta.color}>
                                          {polMeta.label}
                                        </Badge>
                                        {delta.squares.map((sq) => (
                                          <Badge
                                            key={sq}
                                            size="xs"
                                            variant="outline"
                                            color="gray"
                                            tt="none"
                                            ff="monospace"
                                          >
                                            {sq}
                                          </Badge>
                                        ))}
                                      </Group>
                                      <Text size="xs">{delta.fact}</Text>
                                    </Stack>
                                  </Paper>
                                );
                              })
                            )}
                          </Stack>

                          {/* PV Outcome */}
                          {activeConcepts.pv_outcome && (
                            <Stack gap={4}>
                              <Text size="xs" fw={700}>
                                Issue de la variante principale
                              </Text>
                              <Group gap={6} wrap="wrap">
                                <Badge
                                  size="xs"
                                  variant="light"
                                  color={
                                    activeConcepts.pv_outcome.material_delta_for_mover > 0
                                      ? "teal"
                                      : activeConcepts.pv_outcome.material_delta_for_mover < 0
                                        ? "red"
                                        : "gray"
                                  }
                                >
                                  Matériel :{" "}
                                  {activeConcepts.pv_outcome.material_delta_for_mover > 0
                                    ? "+"
                                    : ""}
                                  {activeConcepts.pv_outcome.material_delta_for_mover}
                                </Badge>
                                {activeConcepts.pv_outcome.ends_in_checkmate && (
                                  <Badge size="xs" variant="filled" color="red">
                                    Mat forcé
                                  </Badge>
                                )}
                                {activeConcepts.pv_outcome.checks_count > 0 && (
                                  <Badge size="xs" variant="outline" color="orange">
                                    {activeConcepts.pv_outcome.checks_count} échec
                                    {activeConcepts.pv_outcome.checks_count > 1 ? "s" : ""}
                                  </Badge>
                                )}
                              </Group>
                              {activeConcepts.pv_outcome.pv_san.length > 0 && (
                                <Text size="xs" ff="monospace" c="dimmed">
                                  {activeConcepts.pv_outcome.pv_san.join(" ")}
                                </Text>
                              )}
                            </Stack>
                          )}

                          {/* Vulnerabilities */}
                          <Stack gap={6}>
                            <Text size="xs" fw={700}>
                              Pièces vulnérables
                            </Text>
                            {activeConcepts.before.vulnerabilities.length === 0 &&
                            (activeConcepts.after_played?.vulnerabilities.length ?? 0) === 0 ? (
                              <Text size="xs" c="dimmed">
                                Aucune pièce en prise ou sous-défendue détectée.
                              </Text>
                            ) : (
                              <>
                                {renderVulnerabilityList(
                                  "Position avant le coup",
                                  activeConcepts.before.vulnerabilities,
                                )}
                                {activeConcepts.after_played &&
                                  renderVulnerabilityList(
                                    "Après le coup joué",
                                    activeConcepts.after_played.vulnerabilities,
                                  )}
                              </>
                            )}
                          </Stack>

                          {/* Tactical Motifs */}
                          <Stack gap={6}>
                            <Text size="xs" fw={700}>
                              Motifs tactiques
                            </Text>
                            {activeConcepts.before.tactical_motifs.length === 0 &&
                            (activeConcepts.after_played?.tactical_motifs.length ?? 0) === 0 ? (
                              <Text size="xs" c="dimmed">
                                Aucun motif tactique (clouage, fourchette, surcharge) détecté.
                              </Text>
                            ) : (
                              <>
                                {renderMotifList(
                                  "Position avant le coup",
                                  activeConcepts.before.tactical_motifs,
                                )}
                                {activeConcepts.after_played &&
                                  renderMotifList(
                                    "Après le coup joué",
                                    activeConcepts.after_played.tactical_motifs,
                                  )}
                              </>
                            )}
                          </Stack>
                        </Stack>
                      ) : null}
                    </Stack>
                  </Collapse>
                </Paper>
              )}
            </Stack>
          </ScrollArea>
        )}
      </Box>
    </Box>
  );
}

export default CoachBoardPanel;
