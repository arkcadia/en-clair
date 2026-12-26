import type { Key } from "@lichess-org/chessground/types";
import {
  Alert,
  Badge,
  Box,
  Button,
  Checkbox,
  Collapse,
  Divider,
  Group,
  MultiSelect,
  NumberInput,
  Paper,
  Select,
  SimpleGrid,
  Skeleton,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconArrowRight,
  IconBulb,
  IconCheck,
  IconChevronDown,
  IconChevronLeft,
  IconChevronRight,
  IconChevronUp,
  IconExternalLink,
  IconInfoCircle,
  IconRefresh,
  IconRestore,
  IconSparkles,
  IconTrash,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useSetAtom, useStore as useJotaiStore } from "jotai";
import { useEffect, useMemo, useRef, useState } from "react";
import useSWR from "swr";
import {
  commands,
  type CoachExplanationResult,
  type SrsMoveCheckResult,
  type SrsQueueCard,
  type SrsSyncResult,
} from "@/bindings";
import { Chessground } from "@/chessground/Chessground";
import { activeTabAtom, tabFamily, tabsAtom } from "@/state/atoms";
import { unwrap } from "@/utils/unwrap";
import { coachTabMomentsAtom } from "./coachBoardContext";
import { CoachMarkdown } from "./CoachMarkdown";
import { CoachSimilarPuzzlesCard } from "./CoachSimilarPuzzlesCard";
import {
  applyUciSequence,
  buildSrsBoardShapes,
  computeLegalDests,
  formatSrsIntervalHours,
  getSrsRatingMeta,
  getTurnColor,
  isPromotionMove,
  normalizeSrsRating,
  SRS_RATING_ORDER,
  type SrsRatingValue,
  srsCardToCriticalMoment,
} from "./coachSrsUtils";
import {
  formatCoachDate,
  formatCoachScoreCp,
  formatMoveNumber,
  getPhaseMeta,
  getSeverityMeta,
  getTagMeta,
  openCriticalMomentInBoardTab,
  parseUciSquares,
} from "./coachUtils";

interface CoachSrsPanelProps {
  playerName: string;
  sourceDb: string | null;
  tagFilter: string | null;
  onTagFilterChange: (tag: string | null) => void;
  refreshNonce: number;
  onDeckChanged?: () => void;
}

interface CardAttemptState {
  momentId: string;
  wrongAttempts: number;
  hintLevelUsed: number;
  hintResult: CoachExplanationResult | null;
  fullExplanation: CoachExplanationResult | null;
  checkResult: SrsMoveCheckResult | null;
  solved: boolean;
  revealed: boolean;
  pvStep: number;
  pendingPromotion: { orig: string; dest: string } | null;
  lastMove: [Key, Key] | undefined;
}

const KNOWN_TAG_OPTIONS = [
  { value: "", label: "Tous les tags" },
  { value: "hanging_piece", label: "Pièce en prise" },
  { value: "missed_tactic", label: "Tactique manquée" },
  { value: "prophylaxis_failure", label: "Défaut de prophylaxie" },
  { value: "bad_trade", label: "Mauvais échange" },
  { value: "allowed_mate", label: "Mat autorisé" },
  { value: "missed_mate", label: "Mat manqué" },
  { value: "time_trouble", label: "Zeitnot" },
  { value: "impulsive_move", label: "Coup impulsif" },
  { value: "overthinking_error", label: "Sur-réflexion" },
  { value: "endgame_pawn", label: "Finale de pions" },
  { value: "endgame_rook", label: "Finale de tours" },
  { value: "endgame_minor", label: "Finale de pièces mineures" },
  { value: "endgame_queen", label: "Finale de dames" },
  { value: "endgame_heavy_or_mixed", label: "Finale mixte" },
];

const SEVERITY_OPTIONS = [
  { value: "blunder", label: "Gaffe" },
  { value: "missed_win", label: "Gain manqué" },
  { value: "mistake", label: "Erreur" },
  { value: "inaccuracy", label: "Imprécision" },
];

const PROMOTION_CHOICES: Array<{ uci: "q" | "r" | "b" | "n"; label: string }> = [
  { uci: "q", label: "Dame (D)" },
  { uci: "r", label: "Tour (T)" },
  { uci: "b", label: "Fou (F)" },
  { uci: "n", label: "Cavalier (C)" },
];

function createEmptyAttempt(momentId: string): CardAttemptState {
  return {
    momentId,
    wrongAttempts: 0,
    hintLevelUsed: 0,
    hintResult: null,
    fullExplanation: null,
    checkResult: null,
    solved: false,
    revealed: false,
    pvStep: 0,
    pendingPromotion: null,
    lastMove: undefined,
  };
}

function getIntervalForRating(card: SrsQueueCard, rating: SrsRatingValue): number {
  switch (rating) {
    case "again":
      return card.intervals.again_hours;
    case "hard":
      return card.intervals.hard_hours;
    case "good":
      return card.intervals.good_hours;
    case "easy":
      return card.intervals.easy_hours;
  }
}

function computeElapsedSolveSec(
  timer: { momentId: string; startedAtMs: number },
  momentId: string,
): number | null {
  if (!momentId || timer.momentId !== momentId || timer.startedAtMs <= 0) {
    return null;
  }
  return Math.max(0, (Date.now() - timer.startedAtMs) / 1000);
}

function StatKpi({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: string;
}) {
  return (
    <Paper withBorder p="xs" radius="md">
      <Stack gap={2}>
        <Text size="xs" c="dimmed" fw={600}>
          {label}
        </Text>
        <Text size="lg" fw={700} c={accent}>
          {value}
        </Text>
      </Stack>
    </Paper>
  );
}

export function CoachSrsPanel({
  playerName,
  sourceDb,
  tagFilter,
  onTagFilterChange,
  refreshNonce,
  onDeckChanged,
}: CoachSrsPanelProps) {
  const navigate = useNavigate();
  const jotaiStore = useJotaiStore();
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const setTabMoments = useSetAtom(coachTabMomentsAtom);

  const [phaseFilter, setPhaseFilter] = useState<string | null>(null);
  const [includeNew, setIncludeNew] = useState(true);
  const [syncOptionsOpen, setSyncOptionsOpen] = useState(false);
  const [syncSeverities, setSyncSeverities] = useState<string[]>([
    "blunder",
    "missed_win",
    "mistake",
  ]);
  const [minWcLoss, setMinWcLoss] = useState<number>(12);

  const [syncing, setSyncing] = useState(false);
  const [syncResult, setSyncResult] = useState<SrsSyncResult | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [attemptState, setAttemptState] = useState<CardAttemptState>(() =>
    createEmptyAttempt(""),
  );
  const [checkingMove, setCheckingMove] = useState(false);
  const [loadingHintLevel, setLoadingHintLevel] = useState<number | null>(null);
  const [loadingFullExplain, setLoadingFullExplain] = useState(false);
  const [submittingReview, setSubmittingReview] = useState(false);
  const [managingCard, setManagingCard] = useState(false);
  const [openingFullGame, setOpeningFullGame] = useState(false);

  const trimmedPlayer = playerName.trim();

  const {
    data: queueData,
    error: queueErr,
    isLoading: queueLoading,
    mutate: mutateQueue,
  } = useSWR(
    trimmedPlayer
      ? [
          "coach-srs-queue",
          trimmedPlayer,
          sourceDb,
          tagFilter,
          phaseFilter,
          includeNew,
          refreshNonce,
        ]
      : null,
    async () =>
      unwrap(
        await commands.coachGetSrsQueue({
          player_name: trimmedPlayer,
          source_db: sourceDb,
          tag_filter: tagFilter,
          phase_filter: phaseFilter,
          limit: 50,
          include_new: includeNew,
        }),
      ),
  );

  const queueError = queueErr
    ? queueErr instanceof Error
      ? queueErr.message
      : String(queueErr)
    : null;

  const cards = queueData?.cards ?? [];
  const stats = queueData?.stats ?? null;
  const currentCard: SrsQueueCard | null = cards[0] ?? null;
  const currentMomentId = currentCard?.moment_id ?? "";

  // Track solve start timestamp in a ref whenever the active card changes (zero setState).
  const cardTimerRef = useRef<{ momentId: string; startedAtMs: number }>({
    momentId: "",
    startedAtMs: 0,
  });
  useEffect(() => {
    if (currentMomentId && cardTimerRef.current.momentId !== currentMomentId) {
      cardTimerRef.current = {
        momentId: currentMomentId,
        startedAtMs: Date.now(),
      };
    }
  }, [currentMomentId]);

  const attempt: CardAttemptState =
    attemptState.momentId === currentMomentId
      ? attemptState
      : createEmptyAttempt(currentMomentId);

  const isResolved = attempt.solved || attempt.revealed;

  const pvMoves = useMemo(() => {
    if (!currentCard) return [];
    const tokens = currentCard.best_pv_uci
      .split(/\s+/)
      .map((t) => t.trim())
      .filter(Boolean);
    if (tokens.length > 0) return tokens;
    return currentCard.best_uci.trim() ? [currentCard.best_uci.trim()] : [];
  }, [currentCard]);

  const pvSequence = useMemo(() => {
    if (!currentCard) return { fens: [], sans: [] };
    return applyUciSequence(currentCard.fen_before, pvMoves);
  }, [currentCard, pvMoves]);

  const displayFen = useMemo(() => {
    if (!currentCard) return "";
    if (!isResolved) return currentCard.fen_before;
    const clampedStep = Math.max(0, Math.min(attempt.pvStep, pvSequence.fens.length - 1));
    return pvSequence.fens[clampedStep] ?? currentCard.fen_before;
  }, [currentCard, isResolved, attempt.pvStep, pvSequence.fens]);

  const legalDests = useMemo(
    () => (currentCard && !isResolved ? computeLegalDests(currentCard.fen_before) : new Map()),
    [currentCard, isResolved],
  );

  const turnColor = useMemo(
    () => (displayFen ? getTurnColor(displayFen) : "white"),
    [displayFen],
  );

  const boardShapes = useMemo(() => {
    if (!currentCard) return [];
    // Hide solution arrow once the user steps further along the PV beyond step 0
    if (isResolved && attempt.pvStep > 0) {
      return [];
    }
    return buildSrsBoardShapes({
      solved: isResolved,
      hintLevelUsed: attempt.hintLevelUsed,
      hintResult: attempt.hintResult,
      bestUci: currentCard.best_uci,
    });
  }, [currentCard, isResolved, attempt.pvStep, attempt.hintLevelUsed, attempt.hintResult]);

  const displayLastMove = useMemo((): [Key, Key] | undefined => {
    if (!currentCard) return undefined;
    if (isResolved && attempt.pvStep > 0) {
      const uci = pvMoves[attempt.pvStep - 1];
      const squares = uci ? parseUciSquares(uci) : null;
      return squares ? [squares.orig, squares.dest] : undefined;
    }
    return attempt.lastMove;
  }, [currentCard, isResolved, attempt.pvStep, attempt.lastMove, pvMoves]);

  const suggestedRating: SrsRatingValue = useMemo(() => {
    if (attempt.checkResult?.suggested_rating) {
      return normalizeSrsRating(attempt.checkResult.suggested_rating);
    }
    if (attempt.hintLevelUsed >= 3 || attempt.wrongAttempts >= 2) {
      return "again";
    }
    if (attempt.hintLevelUsed === 2 || attempt.wrongAttempts === 1) {
      return "hard";
    }
    return "good";
  }, [attempt.checkResult, attempt.hintLevelUsed, attempt.wrongAttempts]);

  const handleSyncDeck = async () => {
    if (!trimmedPlayer) return;
    setSyncing(true);
    setActionError(null);
    setSyncResult(null);
    try {
      const res = await commands.coachSyncSrsDeck({
        player_name: trimmedPlayer,
        source_db: sourceDb,
        severities:
          syncSeverities.length > 0 ? syncSeverities : ["blunder", "missed_win", "mistake"],
        min_win_chance_loss: minWcLoss,
        tag_filter: tagFilter,
        phase_filter: phaseFilter,
        max_new_cards: null,
      });
      if (res.status === "ok") {
        setSyncResult(res.data);
        await mutateQueue();
        onDeckChanged?.();
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSyncing(false);
    }
  };

  const submitCandidateMove = async (candidateUci: string) => {
    if (!currentCard || isResolved) return;
    setCheckingMove(true);
    setActionError(null);
    const baseAttempt =
      attemptState.momentId === currentCard.moment_id
        ? attemptState
        : createEmptyAttempt(currentCard.moment_id);

    const solveTimeSec = computeElapsedSolveSec(cardTimerRef.current, currentMomentId);

    try {
      const res = await commands.coachCheckSrsMove({
        moment_id: currentCard.moment_id,
        candidate_uci: candidateUci,
        wrong_attempts: baseAttempt.wrongAttempts,
        hint_level_used: baseAttempt.hintLevelUsed,
        solve_time_sec: solveTimeSec,
      });

      if (res.status === "ok") {
        const check = res.data;
        if (check.status === "best") {
          const bestSquares = parseUciSquares(currentCard.best_uci);
          setAttemptState({
            ...baseAttempt,
            pendingPromotion: null,
            checkResult: check,
            solved: true,
            pvStep: pvSequence.fens.length > 1 ? 1 : 0,
            lastMove: bestSquares ? [bestSquares.orig, bestSquares.dest] : undefined,
          });
        } else {
          setAttemptState({
            ...baseAttempt,
            pendingPromotion: null,
            checkResult: check,
            wrongAttempts:
              check.status === "illegal"
                ? baseAttempt.wrongAttempts
                : baseAttempt.wrongAttempts + 1,
            lastMove: undefined,
          });
        }
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setCheckingMove(false);
    }
  };

  const handleBoardMove = (orig: Key, dest: Key) => {
    if (!currentCard || isResolved || checkingMove) return;
    if (isPromotionMove(currentCard.fen_before, orig, dest)) {
      setAttemptState({
        ...attempt,
        pendingPromotion: { orig, dest },
      });
      return;
    }
    void submitCandidateMove(`${orig}${dest}`);
  };

  const handleRequestHint = async (level: 1 | 2 | 3) => {
    if (!currentCard) return;
    setLoadingHintLevel(level);
    setActionError(null);
    const baseAttempt =
      attemptState.momentId === currentCard.moment_id
        ? attemptState
        : createEmptyAttempt(currentCard.moment_id);

    try {
      const res = await commands.coachExplainMoment({
        moment_id: currentCard.moment_id,
        mode: "socratic_hint",
        hint_level: level,
        force_regenerate: false,
      });

      if (res.status === "ok") {
        const nextHintLevel = Math.max(baseAttempt.hintLevelUsed, level);
        const nowRevealed = level >= 3 || baseAttempt.revealed;
        setAttemptState({
          ...baseAttempt,
          hintLevelUsed: nextHintLevel,
          hintResult: res.data,
          revealed: nowRevealed,
          pvStep: nowRevealed ? 0 : baseAttempt.pvStep,
          pendingPromotion: null,
        });
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingHintLevel(null);
    }
  };

  const handleRequestFullExplain = async () => {
    if (!currentCard) return;
    setLoadingFullExplain(true);
    setActionError(null);
    try {
      const res = await commands.coachExplainMoment({
        moment_id: currentCard.moment_id,
        mode: "explain",
        force_regenerate: false,
      });
      if (res.status === "ok") {
        setAttemptState((prev) => ({
          ...(prev.momentId === currentCard.moment_id
            ? prev
            : createEmptyAttempt(currentCard.moment_id)),
          fullExplanation: res.data,
        }));
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingFullExplain(false);
    }
  };

  const handleSubmitRating = async (rating: SrsRatingValue) => {
    if (!currentCard) return;
    setSubmittingReview(true);
    setActionError(null);
    const solveTimeSec = computeElapsedSolveSec(cardTimerRef.current, currentMomentId);
    try {
      const res = await commands.coachSubmitSrsReview({
        moment_id: currentCard.moment_id,
        rating,
        wrong_attempts: attempt.wrongAttempts,
        hint_level_used: attempt.hintLevelUsed,
        solve_time_sec: solveTimeSec,
      });
      if (res.status === "ok") {
        setAttemptState(createEmptyAttempt(""));
        cardTimerRef.current = { momentId: "", startedAtMs: 0 };
        await mutateQueue();
        onDeckChanged?.();
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingReview(false);
    }
  };

  const handleManageCard = async (action: "reset" | "remove") => {
    if (!currentCard) return;
    setManagingCard(true);
    setActionError(null);
    try {
      const res = await commands.coachManageSrsCard(currentCard.moment_id, action);
      if (res.status === "ok") {
        setAttemptState(createEmptyAttempt(""));
        cardTimerRef.current = { momentId: "", startedAtMs: 0 };
        await mutateQueue();
        onDeckChanged?.();
      } else {
        setActionError(res.error);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setManagingCard(false);
    }
  };

  const handleOpenFullGame = async () => {
    if (!currentCard) return;
    setOpeningFullGame(true);
    setActionError(null);
    try {
      const moment = srsCardToCriticalMoment(currentCard);
      await openCriticalMomentInBoardTab({
        moment,
        mode: "explain",
        setTabs,
        setActiveTab,
        onLinkTab: (tabId, link) => {
          setTabMoments((prev) => ({ ...prev, [tabId]: link }));
        },
        onSelectCoachPanel: (tabId) => {
          jotaiStore.set(tabFamily(tabId), "coach");
        },
        navigateToBoard: () => navigate({ to: "/" }),
      });
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpeningFullGame(false);
    }
  };

  const similarPuzzleTags = useMemo(() => {
    if (currentCard && isResolved && currentCard.tactical_tags.length > 0) {
      return currentCard.tactical_tags;
    }
    return tagFilter ? [tagFilter] : [];
  }, [currentCard, isResolved, tagFilter]);

  if (!trimmedPlayer) {
    return (
      <Alert color="blue" icon={<IconInfoCircle size={16} />} title="Sélectionnez un joueur">
        <Text size="sm">
          Indiquez un nom de joueur dans le panneau d&apos;analyse ci-dessus pour accéder à votre
          deck de répétition espacée FSRS.
        </Text>
      </Alert>
    );
  }

  return (
    <Stack gap="md">
      {/* A. Deck stats & sync toolbar */}
      {stats && (
        <SimpleGrid cols={{ base: 2, sm: 3, lg: 6 }} spacing="xs">
          <StatKpi
            label="À réviser maintenant"
            value={String(stats.due_now)}
            accent={stats.due_now > 0 ? "blue" : "teal"}
          />
          <StatKpi label="Nouvelles" value={String(stats.new_cards)} />
          <StatKpi label="En apprentissage" value={String(stats.learning_cards)} accent="orange" />
          <StatKpi label="En révision" value={String(stats.review_cards)} />
          <StatKpi label="Révisées aujourd'hui" value={String(stats.reviewed_today)} accent="teal" />
          <StatKpi
            label="Rétention 30j"
            value={
              stats.retention_rate_30d !== null
                ? `${stats.retention_rate_30d.toFixed(0)}%`
                : "—"
            }
          />
        </SimpleGrid>
      )}

      <Paper withBorder p="sm" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" align="end" wrap="wrap" gap="sm">
            <Group gap="sm" align="end" wrap="wrap">
              <Select
                label="Tag"
                size="xs"
                w={190}
                data={KNOWN_TAG_OPTIONS}
                value={tagFilter ?? ""}
                onChange={(val) => onTagFilterChange(val ? val : null)}
              />

              <Select
                label="Phase"
                size="xs"
                w={150}
                value={phaseFilter ?? ""}
                onChange={(val) => setPhaseFilter(val ? val : null)}
                data={[
                  { value: "", label: "Toutes" },
                  { value: "opening", label: "Ouverture" },
                  { value: "middlegame", label: "Milieu de jeu" },
                  { value: "endgame", label: "Finale" },
                ]}
              />

              <Checkbox
                label="Inclure les nouvelles cartes"
                size="xs"
                checked={includeNew}
                onChange={(e) => setIncludeNew(e.currentTarget.checked)}
                pb={6}
              />
            </Group>

            <Group gap="xs">
              <Button
                variant="subtle"
                size="xs"
                rightSection={
                  syncOptionsOpen ? <IconChevronUp size={14} /> : <IconChevronDown size={14} />
                }
                onClick={() => setSyncOptionsOpen((o) => !o)}
              >
                Options de sync
              </Button>
              <Button
                size="xs"
                leftSection={<IconRefresh size={14} />}
                loading={syncing}
                onClick={() => void handleSyncDeck()}
              >
                Synchroniser depuis mes erreurs
              </Button>
            </Group>
          </Group>

          <Collapse expanded={syncOptionsOpen}>
            <Group gap="sm" align="end" pt="xs" wrap="wrap">
              <MultiSelect
                label="Sévérités à enrôler"
                size="xs"
                w={300}
                data={SEVERITY_OPTIONS}
                value={syncSeverities}
                onChange={setSyncSeverities}
              />
              <NumberInput
                label="Perte WinChance min (%)"
                size="xs"
                w={170}
                min={5}
                max={60}
                step={1}
                value={minWcLoss}
                onChange={(val) => setMinWcLoss(typeof val === "number" ? val : 12)}
              />
            </Group>
          </Collapse>

          {syncResult && (
            <Alert
              color="teal"
              withCloseButton
              onClose={() => setSyncResult(null)}
            >
              <Text size="xs">
                +{syncResult.added_cards} nouvelle{syncResult.added_cards > 1 ? "s" : ""} carte
                {syncResult.added_cards > 1 ? "s" : ""} ajoutée
                {syncResult.added_cards > 1 ? "s" : ""}, {syncResult.already_enrolled} déjà dans
                le deck ({syncResult.total_deck_size} au total).
              </Text>
            </Alert>
          )}
        </Stack>
      </Paper>

      {(queueError || actionError) && (
        <Alert
          color="red"
          title="Erreur SRS"
          withCloseButton={Boolean(actionError)}
          onClose={() => setActionError(null)}
        >
          <Text size="sm">{actionError ?? queueError}</Text>
        </Alert>
      )}

      {/* B. Active interactive card session */}
      {queueLoading && !queueData ? (
        <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
          <Skeleton height={420} radius="md" />
          <Skeleton height={420} radius="md" />
        </SimpleGrid>
      ) : !currentCard ? (
        <Alert
          color="teal"
          icon={<IconCheck size={16} />}
          title={
            stats && stats.total_cards > 0
              ? "Aucune carte à réviser pour le moment !"
              : "Votre deck SRS est vide"
          }
        >
          <Text size="sm">
            {stats && stats.total_cards > 0
              ? "Toutes vos cartes dues correspondant aux filtres actuels sont à jour. Cliquez sur « Synchroniser depuis mes erreurs » ou ajustez les filtres pour en ajouter."
              : "Cliquez sur « Synchroniser depuis mes erreurs » pour transformer vos moments critiques en cartes d'entraînement FSRS."}
          </Text>
        </Alert>
      ) : (
        <Paper withBorder p="md" radius="md">
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="lg" style={{ alignItems: "start" }}>
            {/* Left column — Interactive Chessground */}
            <Stack gap="sm" align="center">
              {/* Zero-spoiler header */}
              <Group justify="space-between" w="100%" wrap="wrap" gap="xs">
                <Group gap="xs" wrap="wrap">
                  <Badge variant="filled" color="blue" size="sm">
                    Carte 1 / {cards.length}
                  </Badge>
                  <Badge
                    variant="outline"
                    color={currentCard.player_color === "white" ? "gray" : "dark"}
                    size="sm"
                  >
                    Trait aux {currentCard.player_color === "white" ? "Blancs" : "Noirs"}
                  </Badge>
                  <Badge
                    variant="light"
                    color={getPhaseMeta(currentCard.phase).color}
                    size="sm"
                  >
                    {getPhaseMeta(currentCard.phase).label}
                  </Badge>
                </Group>
                <Text size="xs" c="dimmed">
                  vs{" "}
                  <Text span fw={600}>
                    {currentCard.opponent_name || "Adversaire inconnu"}
                  </Text>{" "}
                  · {formatCoachDate(currentCard.played_at)} · coup{" "}
                  {formatMoveNumber(currentCard.ply)}
                </Text>
              </Group>

              {/* Square Chessground container */}
              <Box
                w="100%"
                maw={480}
                style={{
                  aspectRatio: "1 / 1",
                  position: "relative",
                }}
              >
                <Chessground
                  fen={displayFen}
                  orientation={currentCard.player_color === "black" ? "black" : "white"}
                  turnColor={turnColor}
                  coordinates
                  lastMove={displayLastMove}
                  movable={{
                    free: false,
                    color:
                      !isResolved && !checkingMove && !attempt.pendingPromotion
                        ? turnColor
                        : undefined,
                    dests: legalDests,
                    showDests: true,
                    events: {
                      after: (orig, dest) => {
                        handleBoardMove(orig, dest);
                      },
                    },
                  }}
                  drawable={{
                    enabled: true,
                    visible: true,
                    autoShapes: boardShapes,
                  }}
                />
              </Box>

              {/* Promotion picker */}
              {attempt.pendingPromotion && (
                <Paper withBorder p="xs" radius="sm" w="100%" maw={480}>
                  <Group justify="space-between" align="center" wrap="wrap" gap="xs">
                    <Text size="xs" fw={600}>
                      Promotion ({attempt.pendingPromotion.orig} → {attempt.pendingPromotion.dest})
                    </Text>
                    <Group gap={6}>
                      {PROMOTION_CHOICES.map((choice) => (
                        <Button
                          key={choice.uci}
                          size="compact-xs"
                          variant="light"
                          onClick={() => {
                            const pending = attempt.pendingPromotion;
                            if (!pending) return;
                            void submitCandidateMove(`${pending.orig}${pending.dest}${choice.uci}`);
                          }}
                        >
                          {choice.label}
                        </Button>
                      ))}
                      <Button
                        size="compact-xs"
                        variant="subtle"
                        color="gray"
                        onClick={() =>
                          setAttemptState({
                            ...attempt,
                            pendingPromotion: null,
                          })
                        }
                      >
                        Annuler
                      </Button>
                    </Group>
                  </Group>
                </Paper>
              )}

              {/* Move attempt feedback */}
              {attempt.checkResult && !isResolved && (
                <Box w="100%" maw={480}>
                  {attempt.checkResult.status === "repeated_blunder" ? (
                    <Alert
                      color="red"
                      icon={<IconAlertTriangle size={16} />}
                      title="Même gaffe que dans ta partie !"
                    >
                      <Stack gap="xs">
                        <Text size="xs">
                          Tu viens de rejouer exactement la même gaffe que dans ta partie !
                        </Text>
                        <Group>
                          <Button
                            size="compact-xs"
                            variant="light"
                            color="red"
                            leftSection={<IconBulb size={13} />}
                            loading={loadingHintLevel === 1}
                            onClick={() => void handleRequestHint(1)}
                          >
                            Demander l&apos;Indice 1
                          </Button>
                        </Group>
                      </Stack>
                    </Alert>
                  ) : (
                    <Alert color="orange" icon={<IconInfoCircle size={16} />}>
                      <Text size="xs">
                        Ce n&apos;est pas le meilleur coup — essaie encore ou demande un indice.
                      </Text>
                    </Alert>
                  )}
                </Box>
              )}

              {attempt.solved && (
                <Box w="100%" maw={480}>
                  <Alert color="teal" icon={<IconCheck size={16} />}>
                    <Text size="xs" fw={600}>
                      Excellent ! {currentCard.best_san} est bien le meilleur coup.
                    </Text>
                  </Alert>
                </Box>
              )}

              {/* PV Stepper once resolved */}
              {isResolved && pvSequence.sans.length > 0 && (
                <Paper withBorder p="xs" radius="sm" w="100%" maw={480}>
                  <Stack gap="xs">
                    <Group justify="space-between" align="center">
                      <Text size="xs" fw={600}>
                        Variante principale ({attempt.pvStep} / {pvSequence.sans.length})
                      </Text>
                      <Group gap={6}>
                        <Button
                          size="compact-xs"
                          variant="default"
                          disabled={attempt.pvStep <= 0}
                          onClick={() =>
                            setAttemptState({
                              ...attempt,
                              pvStep: Math.max(0, attempt.pvStep - 1),
                            })
                          }
                        >
                          <IconChevronLeft size={14} />
                        </Button>
                        <Button
                          size="compact-xs"
                          variant="default"
                          disabled={attempt.pvStep >= pvSequence.sans.length}
                          onClick={() =>
                            setAttemptState({
                              ...attempt,
                              pvStep: Math.min(pvSequence.sans.length, attempt.pvStep + 1),
                            })
                          }
                        >
                          <IconChevronRight size={14} />
                        </Button>
                      </Group>
                    </Group>

                    <Group gap={4} wrap="wrap">
                      {pvSequence.sans.map((san, idx) => {
                        const step = idx + 1;
                        return (
                          <Button
                            key={`${step}-${san}`}
                            size="compact-xs"
                            variant={attempt.pvStep === step ? "filled" : "subtle"}
                            color={attempt.pvStep === step ? "teal" : "gray"}
                            onClick={() =>
                              setAttemptState({
                                ...attempt,
                                pvStep: step,
                              })
                            }
                          >
                            {san}
                          </Button>
                        );
                      })}
                    </Group>
                  </Stack>
                </Paper>
              )}
            </Stack>

            {/* Right column — Socratic hints, FSRS ratings & actions */}
            <Stack gap="md">
              {!isResolved ? (
                <>
                  <Stack gap="xs">
                    <Title order={4}>Trouve le meilleur coup</Title>
                    <Text size="sm" c="dimmed">
                      Joue directement sur l&apos;échiquier. Si tu hésites, utilise les indices
                      socratiques progressifs sans te spoiler la réponse.
                    </Text>
                  </Stack>

                  <Group gap="xs" wrap="wrap">
                    <Button
                      size="xs"
                      variant={attempt.hintLevelUsed >= 1 ? "filled" : "light"}
                      color="blue"
                      leftSection={<IconBulb size={14} />}
                      loading={loadingHintLevel === 1}
                      disabled={loadingHintLevel !== null}
                      onClick={() => void handleRequestHint(1)}
                    >
                      Indice 1 (Thème)
                    </Button>
                    <Button
                      size="xs"
                      variant={attempt.hintLevelUsed >= 2 ? "filled" : "light"}
                      color="yellow"
                      leftSection={<IconBulb size={14} />}
                      loading={loadingHintLevel === 2}
                      disabled={loadingHintLevel !== null}
                      onClick={() => void handleRequestHint(2)}
                    >
                      Indice 2 (Zone clé)
                    </Button>
                    <Button
                      size="xs"
                      variant="light"
                      color="red"
                      leftSection={<IconSparkles size={14} />}
                      loading={loadingHintLevel === 3}
                      disabled={loadingHintLevel !== null}
                      onClick={() => void handleRequestHint(3)}
                    >
                      Indice 3 (Révéler la solution)
                    </Button>
                  </Group>

                  {attempt.hintResult && (
                    <Paper withBorder p="sm" radius="md">
                      <Stack gap="xs">
                        <Group justify="space-between">
                          <Badge size="xs" variant="light" color="blue">
                            Indice palier {attempt.hintLevelUsed}
                          </Badge>
                          <Text size="xs" c="dimmed">
                            {attempt.hintResult.provider_used} · {attempt.hintResult.model_used}
                          </Text>
                        </Group>
                        <CoachMarkdown content={attempt.hintResult.explanation_md} />
                      </Stack>
                    </Paper>
                  )}

                  <Group gap="xs">
                    <Badge size="xs" variant="light" color="gray">
                      Essais ratés : {attempt.wrongAttempts}
                    </Badge>
                    <Badge size="xs" variant="light" color="gray">
                      Indice max : {attempt.hintLevelUsed} / 3
                    </Badge>
                  </Group>
                </>
              ) : (
                <>
                  {/* Post-resolution summary */}
                  <Stack gap="xs">
                    <Group justify="space-between" wrap="wrap">
                      <Title order={4}>Résultat & révision FSRS</Title>
                      <Badge
                        color={getSeverityMeta(currentCard.severity).color}
                        variant="filled"
                        size="sm"
                      >
                        {getSeverityMeta(currentCard.severity).label} (-
                        {currentCard.win_chance_loss.toFixed(1)}% WC)
                      </Badge>
                    </Group>

                    <Group gap="xs" wrap="wrap" align="center">
                      <Badge color="red" variant="light" size="md" tt="none">
                        Partie : {currentCard.played_san}
                      </Badge>
                      <IconArrowRight size={14} />
                      <Badge color="teal" variant="light" size="md" tt="none">
                        Meilleur : {currentCard.best_san}
                      </Badge>
                      <Text size="xs" c="dimmed" ff="monospace">
                        {formatCoachScoreCp(currentCard.eval_before_cp)} →{" "}
                        {formatCoachScoreCp(currentCard.eval_after_cp)}
                      </Text>
                    </Group>

                    {currentCard.tactical_tags.length > 0 && (
                      <Group gap={6} wrap="wrap">
                        {currentCard.tactical_tags.map((tag) => {
                          const meta = getTagMeta(tag);
                          return (
                            <Badge key={tag} size="xs" variant="light" color={meta.color}>
                              {meta.label}
                            </Badge>
                          );
                        })}
                      </Group>
                    )}
                  </Stack>

                  {/* FSRS 4-button rating bar */}
                  <Paper withBorder p="sm" radius="md">
                    <Stack gap="xs">
                      <Text size="xs" fw={600} c="dimmed" tt="uppercase">
                        Évalue ta facilité de rappel
                      </Text>
                      <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="xs">
                        {SRS_RATING_ORDER.map((ratingValue) => {
                          const meta = getSrsRatingMeta(ratingValue);
                          const isSuggested = suggestedRating === ratingValue;
                          const intervalLabel = formatSrsIntervalHours(
                            getIntervalForRating(currentCard, ratingValue),
                          );

                          return (
                            <Button
                              key={ratingValue}
                              color={meta.color}
                              variant={isSuggested ? "filled" : "light"}
                              h="auto"
                              py="xs"
                              loading={submittingReview}
                              disabled={submittingReview}
                              onClick={() => void handleSubmitRating(ratingValue)}
                            >
                              <Stack gap={2} align="center">
                                <Group gap={4}>
                                  <Text size="xs" fw={700}>
                                    {meta.label}
                                  </Text>
                                </Group>
                                <Text size="xs" opacity={0.9}>
                                  {intervalLabel}
                                </Text>
                                {isSuggested && (
                                  <Badge size="xs" variant="white" color={meta.color}>
                                    Suggéré
                                  </Badge>
                                )}
                              </Stack>
                            </Button>
                          );
                        })}
                      </SimpleGrid>
                    </Stack>
                  </Paper>

                  {/* Hint or Full explanation display */}
                  {(attempt.fullExplanation || attempt.hintResult) && (
                    <Paper withBorder p="sm" radius="md">
                      <Stack gap="xs">
                        <Group justify="space-between" wrap="wrap">
                          <Badge size="xs" variant="light" color="teal">
                            {attempt.fullExplanation ? "Explication complète" : "Solution"}
                          </Badge>
                          <Text size="xs" c="dimmed">
                            {(attempt.fullExplanation ?? attempt.hintResult)?.provider_used} ·{" "}
                            {(attempt.fullExplanation ?? attempt.hintResult)?.model_used}
                          </Text>
                        </Group>
                        <CoachMarkdown
                          content={
                            (attempt.fullExplanation ?? attempt.hintResult)?.explanation_md ?? ""
                          }
                        />
                      </Stack>
                    </Paper>
                  )}

                  <Divider />

                  {/* Secondary actions */}
                  <Group gap="xs" wrap="wrap">
                    <Button
                      size="xs"
                      variant="light"
                      leftSection={<IconSparkles size={14} />}
                      loading={loadingFullExplain}
                      onClick={() => void handleRequestFullExplain()}
                    >
                      Explication complète
                    </Button>
                    <Button
                      size="xs"
                      variant="default"
                      leftSection={<IconExternalLink size={14} />}
                      loading={openingFullGame}
                      onClick={() => void handleOpenFullGame()}
                    >
                      Ouvrir la partie complète
                    </Button>
                    <Button
                      size="xs"
                      variant="subtle"
                      color="gray"
                      leftSection={<IconRestore size={14} />}
                      loading={managingCard}
                      onClick={() => void handleManageCard("reset")}
                    >
                      Réinitialiser
                    </Button>
                    <Button
                      size="xs"
                      variant="subtle"
                      color="red"
                      leftSection={<IconTrash size={14} />}
                      loading={managingCard}
                      onClick={() => void handleManageCard("remove")}
                    >
                      Retirer du deck
                    </Button>
                  </Group>
                </>
              )}
            </Stack>
          </SimpleGrid>
        </Paper>
      )}

      {/* C. Similar puzzles reinforcement */}
      <CoachSimilarPuzzlesCard tags={similarPuzzleTags} />
    </Stack>
  );
}
