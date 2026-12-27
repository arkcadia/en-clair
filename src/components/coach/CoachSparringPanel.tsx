import type { Key } from "@lichess-org/chessground/types";
import {
  Alert,
  Badge,
  Box,
  Button,
  Code,
  Collapse,
  Divider,
  Group,
  MultiSelect,
  NumberInput,
  Paper,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  TextInput,
  Title,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconArrowBackUp,
  IconCheck,
  IconChevronDown,
  IconChevronUp,
  IconCpu,
  IconExternalLink,
  IconFlag,
  IconHistory,
  IconInfoCircle,
  IconPlayerPlay,
  IconRefresh,
  IconShieldCheck,
  IconSwords,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { INITIAL_FEN } from "chessops/fen";
import { useAtom, useAtomValue, useSetAtom, useStore as useJotaiStore } from "jotai";
import { useMemo, useRef, useState } from "react";
import useSWR from "swr";
import {
  commands,
  type GoMode,
  type SparringScenario,
  type SparringSessionRecord,
  type SparringSessionSnapshot,
} from "@/bindings";
import { Chessground } from "@/chessground/Chessground";
import { activeTabAtom, enginesAtom, tabFamily, tabsAtom } from "@/state/atoms";
import { positionFromFen } from "@/utils/chessops";
import type { LocalEngine } from "@/utils/engines";
import { unwrap } from "@/utils/unwrap";
import {
  buildSparringShapes,
  detectFrontendMaiaProfile,
  extractLocalEngineOptions,
  getSparringCategoryMeta,
  getSparringTerminationLabel,
  openSparringGameInBoardTab,
  SPARRING_CATEGORY_OPTIONS,
  WATCHABLE_BIAS_OPTIONS,
} from "./coachSparringUtils";
import {
  computeLegalDests,
  getTurnColor,
  isPromotionMove,
} from "./coachSrsUtils";
import {
  formatCoachDate,
  formatCoachScoreCp,
  getResultMeta,
  getTagMeta,
  parseUciSquares,
} from "./coachUtils";

interface CoachSparringPanelProps {
  playerName: string;
  sourceDb: string | null;
  refreshNonce: number;
}

type SetupMode = "scenarios" | "free";
type NonMaiaGoKind = "Time" | "Depth";

const PROMOTION_CHOICES: Array<{ uci: "q" | "r" | "b" | "n"; label: string }> = [
  { uci: "q", label: "Dame (D)" },
  { uci: "r", label: "Tour (T)" },
  { uci: "b", label: "Fou (F)" },
  { uci: "n", label: "Cavalier (C)" },
];

function computeMoveElapsedSec(startedAtMs: number): number | null {
  if (startedAtMs <= 0) return null;
  return Math.max(0, (Date.now() - startedAtMs) / 1000);
}

function nowTimestampMs(): number {
  return Date.now();
}

function formatMovesPairs(movesSan: string[]): Array<{ num: number; white: string; black?: string }> {
  const rows: Array<{ num: number; white: string; black?: string }> = [];
  for (let i = 0; i < movesSan.length; i += 2) {
    rows.push({
      num: Math.floor(i / 2) + 1,
      white: movesSan[i],
      black: movesSan[i + 1],
    });
  }
  return rows;
}

function HistoryKpi({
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
        <Text size="xs" c="dimmed" fw={600} tt="uppercase">
          {label}
        </Text>
        <Text size="lg" fw={700} c={accent}>
          {value}
        </Text>
      </Stack>
    </Paper>
  );
}

export function CoachSparringPanel({
  playerName,
  sourceDb,
  refreshNonce,
}: CoachSparringPanelProps) {
  const navigate = useNavigate();
  const engines = useAtomValue(enginesAtom);
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const jotaiStore = useJotaiStore();

  const trimmedPlayer = playerName.trim();

  const localEngines = useMemo(
    () =>
      (engines ?? []).filter(
        (e): e is LocalEngine => e.type === "local" && Boolean(e.path),
      ),
    [engines],
  );

  // Setup state
  const [setupMode, setSetupMode] = useState<SetupMode>("scenarios");
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [selectedScenarioId, setSelectedScenarioId] = useState<string | null>(null);
  const [freeFen, setFreeFen] = useState<string>(INITIAL_FEN);
  const [freeColor, setFreeColor] = useState<"white" | "black">("white");
  const [setupCollapsed, setSetupCollapsed] = useState(false);

  // Engine & safety-net settings
  const [selectedOpponentId, setSelectedOpponentId] = useState<string | null>(null);
  const [opponentGoKind, setOpponentGoKind] = useState<NonMaiaGoKind>("Time");
  const [opponentTimeMs, setOpponentTimeMs] = useState<number>(500);
  const [opponentDepth, setOpponentDepth] = useState<number>(10);

  const [selectedRefereeId, setSelectedRefereeId] = useState<string>("");
  const [refereeDepth, setRefereeDepth] = useState<number>(10);

  const [safetyNetEnabled, setSafetyNetEnabled] = useState(true);
  const [customWatchedBiases, setCustomWatchedBiases] = useState<string[] | null>(null);
  const [alertOnSevereBlunder, setAlertOnSevereBlunder] = useState(true);

  // Active session state
  const [snapshot, setSnapshot] = useState<SparringSessionSnapshot | null>(null);
  const [starting, setStarting] = useState(false);
  const [submittingMove, setSubmittingMove] = useState(false);
  const [takingBack, setTakingBack] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<{
    orig: string;
    dest: string;
  } | null>(null);
  const [openingReviewId, setOpeningReviewId] = useState<string | null>(null);

  const turnStartedAtRef = useRef<number>(0);

  // Scenarios query
  const {
    data: scenariosData,
    isLoading: loadingScenarios,
    mutate: mutateScenarios,
  } = useSWR(
    trimmedPlayer
      ? ["coach-sparring-scenarios", trimmedPlayer, sourceDb, categoryFilter, refreshNonce]
      : null,
    async () =>
      unwrap(
        await commands.coachListSparringScenarios({
          player_name: trimmedPlayer,
          source_db: sourceDb,
          category: categoryFilter === "all" ? null : categoryFilter,
          limit: 16,
        }),
      ),
  );

  // History query
  const {
    data: historyData,
    isLoading: loadingHistory,
    mutate: mutateHistory,
  } = useSWR(
    trimmedPlayer
      ? ["coach-sparring-history", trimmedPlayer, refreshNonce]
      : null,
    async () =>
      unwrap(await commands.coachListSparringSessions(trimmedPlayer, 20)),
  );

  const scenarios = useMemo(
    () => scenariosData?.scenarios ?? [],
    [scenariosData],
  );
  const recommendedBiases = useMemo(
    () =>
      scenariosData?.recommended_watched_biases ?? [
        "hanging_piece",
        "allowed_mate",
        "prophylaxis_failure",
      ],
    [scenariosData],
  );
  const watchedBiases = customWatchedBiases ?? recommendedBiases;

  // Prefer a Maia engine by default if installed, otherwise first local engine
  const activeOpponentId = useMemo(() => {
    if (selectedOpponentId && localEngines.some((e) => e.id === selectedOpponentId)) {
      return selectedOpponentId;
    }
    const maiaEngine = localEngines.find((e) => detectFrontendMaiaProfile(e).isMaia);
    return (maiaEngine ?? localEngines[0])?.id ?? null;
  }, [localEngines, selectedOpponentId]);

  const opponentEngine = useMemo(
    () => localEngines.find((e) => e.id === activeOpponentId) ?? null,
    [localEngines, activeOpponentId],
  );

  const opponentMaia = useMemo(
    () => (opponentEngine ? detectFrontendMaiaProfile(opponentEngine) : null),
    [opponentEngine],
  );

  const refereeEngine = useMemo(
    () =>
      selectedRefereeId
        ? (localEngines.find((e) => e.id === selectedRefereeId) ?? null)
        : null,
    [localEngines, selectedRefereeId],
  );

  const activeScenario = useMemo<SparringScenario | null>(() => {
    if (scenarios.length === 0) return null;
    if (selectedScenarioId) {
      const found = scenarios.find((s) => s.id === selectedScenarioId);
      if (found) return found;
    }
    return scenarios[0];
  }, [scenarios, selectedScenarioId]);

  const freeFenValid = useMemo(() => {
    const trimmed = freeFen.trim();
    if (!trimmed) return false;
    const [pos] = positionFromFen(trimmed);
    return pos !== null;
  }, [freeFen]);

  const opponentOptions = useMemo(
    () =>
      localEngines.map((eng) => {
        const maia = detectFrontendMaiaProfile(eng);
        const suffix = maia.badgeLabel ? ` [${maia.badgeLabel} · 1 nœud]` : "";
        return {
          value: eng.id,
          label: `${eng.name}${eng.version ? ` (${eng.version})` : ""}${suffix}`,
        };
      }),
    [localEngines],
  );

  const refereeOptions = useMemo(
    () => [
      { value: "", label: "Aucun (Couche 1 instantanée uniquement)" },
      ...localEngines.map((eng) => ({
        value: eng.id,
        label: eng.version ? `${eng.name} (${eng.version})` : eng.name,
      })),
    ],
    [localEngines],
  );

  const startSparring = async (overrideScenario?: SparringScenario) => {
    if (!trimmedPlayer || !opponentEngine || starting) return;

    const chosenScenario =
      overrideScenario ?? (setupMode === "scenarios" ? activeScenario : null);
    if (setupMode === "scenarios" && !chosenScenario) return;
    if (setupMode === "free" && !freeFenValid) return;

    const opponentGoMode: GoMode = opponentMaia?.isMaia
      ? { t: "Nodes", c: 1 }
      : opponentGoKind === "Depth"
        ? { t: "Depth", c: Math.max(1, opponentDepth) }
        : { t: "Time", c: Math.max(100, opponentTimeMs) };

    setStarting(true);
    setSessionError(null);
    setPendingPromotion(null);
    try {
      const snap = unwrap(
        await commands.coachStartSparringSession({
          player_name: trimmedPlayer,
          scenario_kind: chosenScenario ? chosenScenario.category : "free",
          scenario_title: chosenScenario
            ? chosenScenario.title
            : freeFen.trim() === INITIAL_FEN
              ? "Partie libre (Position initiale)"
              : "Partie libre (FEN personnalisé)",
          source_moment_id: chosenScenario?.source_moment_id ?? null,
          start_fen: chosenScenario ? chosenScenario.start_fen : freeFen.trim(),
          player_color: chosenScenario ? chosenScenario.player_color : freeColor,
          opponent_engine_path: opponentEngine.path,
          opponent_engine_name: opponentEngine.name,
          opponent_engine_options: extractLocalEngineOptions(opponentEngine),
          opponent_go_mode: opponentGoMode,
          referee_engine_path: refereeEngine?.path ?? null,
          referee_engine_name: refereeEngine?.name ?? null,
          referee_engine_options: refereeEngine
            ? extractLocalEngineOptions(refereeEngine)
            : [],
          referee_go_mode: refereeEngine
            ? { t: "Depth", c: Math.max(4, refereeDepth) }
            : null,
          safety_net: {
            enabled: safetyNetEnabled,
            watched_biases: watchedBiases,
            alert_on_severe_blunder: alertOnSevereBlunder,
          },
        }),
      );
      setSnapshot(snap);
      setSetupCollapsed(true);
      turnStartedAtRef.current = nowTimestampMs();
      if (snap.status === "finished") {
        void mutateHistory();
      }
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  const submitUciMove = async (uci: string, bypassSafetyNet: boolean) => {
    if (!snapshot || snapshot.status === "finished" || submittingMove) return;
    setSubmittingMove(true);
    setSessionError(null);
    setPendingPromotion(null);
    try {
      const elapsedSec = computeMoveElapsedSec(turnStartedAtRef.current);
      const res = unwrap(
        await commands.coachSubmitSparringMove({
          session_id: snapshot.session_id,
          candidate_uci: uci,
          move_time_sec: elapsedSec,
          bypass_safety_net: bypassSafetyNet,
        }),
      );
      setSnapshot(res.snapshot);
      if (res.status === "played") {
        turnStartedAtRef.current = nowTimestampMs();
      }
      if (res.status === "finished") {
        void mutateHistory();
      }
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingMove(false);
    }
  };

  const handleBoardMove = (orig: Key, dest: Key) => {
    if (!snapshot || snapshot.status === "finished" || submittingMove) return;
    if (isPromotionMove(snapshot.current_fen, orig, dest)) {
      setPendingPromotion({ orig, dest });
      return;
    }
    void submitUciMove(`${orig}${dest}`, false);
  };

  const handleTakeback = async () => {
    if (!snapshot || snapshot.status === "finished" || takingBack) return;
    setTakingBack(true);
    setSessionError(null);
    setPendingPromotion(null);
    try {
      const nextSnap = unwrap(
        await commands.coachTakebackSparringMove(snapshot.session_id),
      );
      setSnapshot(nextSnap);
      turnStartedAtRef.current = nowTimestampMs();
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setTakingBack(false);
    }
  };

  const handleFinish = async (action: "complete_drill" | "resign" | "abort") => {
    if (!snapshot || snapshot.status === "finished" || finishing) return;
    setFinishing(true);
    setSessionError(null);
    setPendingPromotion(null);
    try {
      const nextSnap = unwrap(
        await commands.coachFinishSparringSession({
          session_id: snapshot.session_id,
          action,
        }),
      );
      setSnapshot(nextSnap);
      void mutateHistory();
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : String(err));
    } finally {
      setFinishing(false);
    }
  };

  const handleOpenInBoard = async (params: {
    id: string;
    startFen: string;
    movesUci: string[];
    playerColor: string;
    opponentEngineName: string;
    scenarioTitle: string;
    result?: string | null;
  }) => {
    if (openingReviewId) return;
    setOpeningReviewId(params.id);
    try {
      await openSparringGameInBoardTab({
        startFen: params.startFen,
        movesUci: params.movesUci,
        playerColor: params.playerColor,
        playerName: trimmedPlayer || null,
        opponentEngineName: params.opponentEngineName,
        scenarioTitle: params.scenarioTitle,
        result: params.result,
        setTabs,
        setActiveTab,
        navigateToBoard: () => navigate({ to: "/" }),
        onSelectCoachPanel: (tabId) => {
          jotaiStore.set(tabFamily(tabId), "coach");
        },
      });
    } finally {
      setOpeningReviewId(null);
    }
  };

  const legalDests = useMemo(
    () => (snapshot ? computeLegalDests(snapshot.current_fen) : new Map<Key, Key[]>()),
    [snapshot],
  );
  const currentTurn = useMemo(
    () => (snapshot ? getTurnColor(snapshot.current_fen) : "white"),
    [snapshot],
  );
  const boardShapes = useMemo(() => buildSparringShapes(snapshot), [snapshot]);
  const lastMovePair = useMemo<[Key, Key] | undefined>(() => {
    if (!snapshot?.last_move_uci) return undefined;
    const sq = parseUciSquares(snapshot.last_move_uci);
    return sq ? [sq.orig, sq.dest] : undefined;
  }, [snapshot]);
  const moveRows = useMemo(
    () => formatMovesPairs(snapshot?.moves_san ?? []),
    [snapshot],
  );

  const isPlayerTurn = Boolean(
    snapshot &&
      snapshot.status !== "finished" &&
      currentTurn === snapshot.player_color &&
      !submittingMove &&
      !takingBack &&
      !finishing,
  );

  const historyStats = historyData?.stats ?? null;
  const historySessions: SparringSessionRecord[] = historyData?.sessions ?? [];

  return (
    <Stack gap="md">
      {/* Configuration & Scenarios Card */}
      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" align="center" wrap="wrap">
            <Group gap="xs">
              <IconSwords size={18} />
              <Title order={4}>Sparring Partner humain &amp; Filet de sécurité</Title>
              {opponentMaia?.badgeLabel && (
                <Badge size="sm" variant="filled" color="teal">
                  {opponentMaia.badgeLabel} · 1 nœud
                </Badge>
              )}
            </Group>

            {snapshot && (
              <Button
                size="xs"
                variant="subtle"
                rightSection={
                  setupCollapsed ? <IconChevronDown size={14} /> : <IconChevronUp size={14} />
                }
                onClick={() => setSetupCollapsed((c) => !c)}
              >
                {setupCollapsed ? "Afficher la configuration" : "Masquer la configuration"}
              </Button>
            )}
          </Group>

          {localEngines.length === 0 && (
            <Alert color="orange" variant="light" icon={<IconAlertTriangle size={16} />}>
              <Text size="xs">
                Aucun moteur UCI local n&apos;est configuré dans en-croissant. Ajoutez Stockfish
                ou Maia Chess dans l&apos;onglet Moteurs pour démarrer un sparring.
              </Text>
            </Alert>
          )}

          <Collapse expanded={!setupCollapsed}>
            <Stack gap="md" mt="xs">
              {/* Engine & Safety Net Configuration */}
              <SimpleGrid
                cols={{ base: 1, md: 2 }}
                spacing="sm"
                style={{ alignItems: "start" }}
              >
                <Paper withBorder p="sm" radius="md">
                  <Stack gap="xs">
                    <Group gap={6}>
                      <IconCpu size={15} />
                      <Text size="sm" fw={600}>
                        Moteur adversaire &amp; arbitre
                      </Text>
                    </Group>

                    <Select
                      label="Adversaire (Maia Chess recommandé)"
                      data={opponentOptions}
                      value={activeOpponentId}
                      onChange={setSelectedOpponentId}
                      disabled={localEngines.length === 0}
                    />

                    {opponentMaia?.isMaia ? (
                      <Group gap="xs">
                        <Badge color="teal" variant="light" size="sm">
                          Preset Maia détecté : GoMode Nodes(1)
                        </Badge>
                        {opponentMaia.detectedElo && (
                          <Text size="xs" c="dimmed">
                            Style humain calibré ~{opponentMaia.detectedElo} Elo
                          </Text>
                        )}
                      </Group>
                    ) : (
                      <Group gap="xs" align="flex-end">
                        <SegmentedControl
                          size="xs"
                          value={opponentGoKind}
                          onChange={(val) =>
                            setOpponentGoKind(val === "Depth" ? "Depth" : "Time")
                          }
                          data={[
                            { value: "Time", label: "Temps (ms)" },
                            { value: "Depth", label: "Profondeur" },
                          ]}
                        />
                        {opponentGoKind === "Time" ? (
                          <NumberInput
                            size="xs"
                            min={100}
                            max={10000}
                            step={100}
                            value={opponentTimeMs}
                            onChange={(v) => {
                              const n = Number(v);
                              if (Number.isFinite(n)) setOpponentTimeMs(n);
                            }}
                            w={120}
                          />
                        ) : (
                          <NumberInput
                            size="xs"
                            min={1}
                            max={24}
                            value={opponentDepth}
                            onChange={(v) => {
                              const n = Number(v);
                              if (Number.isFinite(n)) setOpponentDepth(n);
                            }}
                            w={100}
                          />
                        )}
                      </Group>
                    )}

                    <Divider my={2} />

                    <Group gap="xs" align="flex-end" wrap="wrap">
                      <Select
                        label="Moteur arbitre optionnel (Couche 2)"
                        description="Filtre les faux positifs (ex. sacrifices sains) et détecte les gaffes graves"
                        data={refereeOptions}
                        value={selectedRefereeId}
                        onChange={(val) => setSelectedRefereeId(val ?? "")}
                        style={{ flex: 1 }}
                        disabled={localEngines.length === 0}
                      />
                      {selectedRefereeId && (
                        <NumberInput
                          label="Profondeur"
                          size="xs"
                          min={6}
                          max={18}
                          value={refereeDepth}
                          onChange={(v) => {
                            const n = Number(v);
                            if (Number.isFinite(n)) setRefereeDepth(n);
                          }}
                          w={90}
                        />
                      )}
                    </Group>
                  </Stack>
                </Paper>

                <Paper withBorder p="sm" radius="md">
                  <Stack gap="xs">
                    <Group justify="space-between" align="center">
                      <Group gap={6}>
                        <IconShieldCheck size={15} />
                        <Text size="sm" fw={600}>
                          Filet de sécurité anti-biais en direct
                        </Text>
                      </Group>
                      <Switch
                        checked={safetyNetEnabled}
                        onChange={(e) => setSafetyNetEnabled(e.currentTarget.checked)}
                        label={safetyNetEnabled ? "Actif" : "Inactif"}
                        size="xs"
                      />
                    </Group>

                    <MultiSelect
                      label="Biais surveillés"
                      description="Pré-remplis depuis vos biais les plus coûteux"
                      data={WATCHABLE_BIAS_OPTIONS}
                      value={watchedBiases}
                      onChange={setCustomWatchedBiases}
                      disabled={!safetyNetEnabled}
                    />

                    <Switch
                      checked={alertOnSevereBlunder}
                      onChange={(e) =>
                        setAlertOnSevereBlunder(e.currentTarget.checked)
                      }
                      label="Alerter sur gaffe grave (≥ 25% WinChance ou mat en 1)"
                      size="xs"
                      disabled={!safetyNetEnabled}
                    />
                  </Stack>
                </Paper>
              </SimpleGrid>

              {/* Scenario vs Free mode */}
              <Group justify="space-between" align="center" wrap="wrap">
                <SegmentedControl
                  size="xs"
                  value={setupMode}
                  onChange={(val) =>
                    setSetupMode(val === "free" ? "free" : "scenarios")
                  }
                  data={[
                    { value: "scenarios", label: "Scénarios ciblés (depuis mes parties)" },
                    { value: "free", label: "Partie libre / FEN personnalisé" },
                  ]}
                />

                {setupMode === "scenarios" && (
                  <Group gap="xs" wrap="wrap">
                    <SegmentedControl
                      size="xs"
                      value={categoryFilter}
                      onChange={setCategoryFilter}
                      data={SPARRING_CATEGORY_OPTIONS}
                    />
                    <Button
                      size="xs"
                      variant="default"
                      leftSection={<IconRefresh size={13} />}
                      loading={loadingScenarios}
                      onClick={() => void mutateScenarios()}
                    >
                      Actualiser
                    </Button>
                  </Group>
                )}
              </Group>

              {setupMode === "scenarios" ? (
                scenarios.length === 0 ? (
                  <Alert color="blue" variant="light" icon={<IconInfoCircle size={15} />}>
                    <Text size="xs">
                      Aucun scénario trouvé pour ce filtre. Lancez une analyse batch ou passez en
                      mode <Text span fw={600}>Partie libre / FEN personnalisé</Text>.
                    </Text>
                  </Alert>
                ) : (
                  <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }} spacing="sm">
                    {scenarios.slice(0, 9).map((sc) => {
                      const catMeta = getSparringCategoryMeta(sc.category);
                      const isSelected = activeScenario?.id === sc.id;
                      return (
                        <Paper
                          key={sc.id}
                          withBorder
                          p="sm"
                          radius="md"
                          style={{
                            borderColor: isSelected
                              ? "var(--mantine-color-blue-5)"
                              : undefined,
                            cursor: "pointer",
                          }}
                          onClick={() => setSelectedScenarioId(sc.id)}
                        >
                          <Stack gap={6} justify="space-between" h="100%">
                            <Stack gap={4}>
                              <Group justify="space-between" gap={4} wrap="nowrap">
                                <Badge size="xs" variant="light" color={catMeta.color}>
                                  {catMeta.label}
                                </Badge>
                                <Group gap={4}>
                                  <Badge size="xs" variant="outline" color="gray">
                                    {sc.player_color === "black" ? "Noirs" : "Blancs"}
                                  </Badge>
                                  <Badge size="xs" variant="light" color="gray" ff="monospace">
                                    {formatCoachScoreCp(sc.eval_start_cp)}
                                  </Badge>
                                </Group>
                              </Group>

                              <Text size="xs" fw={600} lineClamp={2}>
                                {sc.title}
                              </Text>
                              <Text size="xs" c="dimmed" lineClamp={2}>
                                {sc.objective}
                              </Text>

                              {sc.target_tags.length > 0 && (
                                <Group gap={4} wrap="wrap">
                                  {sc.target_tags.slice(0, 3).map((tag) => {
                                    const meta = getTagMeta(tag);
                                    return (
                                      <Badge
                                        key={`${sc.id}-${tag}`}
                                        size="xs"
                                        variant="dot"
                                        color={meta.color}
                                      >
                                        {meta.label}
                                      </Badge>
                                    );
                                  })}
                                </Group>
                              )}
                            </Stack>

                            <Button
                              size="xs"
                              variant={isSelected ? "filled" : "light"}
                              leftSection={<IconPlayerPlay size={13} />}
                              loading={starting && isSelected}
                              disabled={!trimmedPlayer || !opponentEngine || starting}
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelectedScenarioId(sc.id);
                                void startSparring(sc);
                              }}
                            >
                              Jouer ce scénario
                            </Button>
                          </Stack>
                        </Paper>
                      );
                    })}
                  </SimpleGrid>
                )
              ) : (
                <Paper withBorder p="sm" radius="md">
                  <Stack gap="sm">
                    <Group gap="xs" align="flex-end" wrap="wrap">
                      <TextInput
                        label="Position FEN de départ"
                        value={freeFen}
                        onChange={(e) => setFreeFen(e.currentTarget.value)}
                        error={!freeFenValid ? "FEN invalide" : undefined}
                        style={{ flex: 1, minWidth: 280 }}
                      />
                      <Button
                        size="xs"
                        variant="default"
                        onClick={() => setFreeFen(INITIAL_FEN)}
                      >
                        Position initiale
                      </Button>
                    </Group>

                    <Group justify="space-between" align="center" wrap="wrap">
                      <Group gap="xs">
                        <Text size="xs" fw={500}>
                          Votre camp :
                        </Text>
                        <SegmentedControl
                          size="xs"
                          value={freeColor}
                          onChange={(val) =>
                            setFreeColor(val === "black" ? "black" : "white")
                          }
                          data={[
                            { value: "white", label: "Blancs" },
                            { value: "black", label: "Noirs" },
                          ]}
                        />
                      </Group>

                      <Button
                        leftSection={<IconPlayerPlay size={15} />}
                        loading={starting}
                        disabled={!trimmedPlayer || !opponentEngine || !freeFenValid || starting}
                        onClick={() => void startSparring()}
                      >
                        Démarrer le sparring
                      </Button>
                    </Group>
                  </Stack>
                </Paper>
              )}
            </Stack>
          </Collapse>
        </Stack>
      </Paper>

      {sessionError && (
        <Alert color="red" variant="light" title="Erreur Sparring">
          <Text size="xs">{sessionError}</Text>
        </Alert>
      )}

      {/* Live Sparring Board & Controls */}
      {snapshot && (
        <Paper withBorder p="md" radius="md">
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="lg">
            {/* Left column: Chessground */}
            <Stack gap="xs">
              <Group justify="space-between" align="center" wrap="wrap">
                <Group gap="xs">
                  <Badge
                    size="sm"
                    variant="light"
                    color={getSparringCategoryMeta(snapshot.scenario_kind).color}
                  >
                    {getSparringCategoryMeta(snapshot.scenario_kind).label}
                  </Badge>
                  <Text size="sm" fw={600}>
                    {snapshot.scenario_title}
                  </Text>
                </Group>
                <Badge size="xs" variant="outline" color="gray">
                  {snapshot.ply_count} demi-coups
                </Badge>
              </Group>

              <Box maw={520} w="100%" mx="auto" style={{ aspectRatio: "1 / 1" }}>
                <Chessground
                  fen={snapshot.current_fen}
                  orientation={snapshot.player_color === "black" ? "black" : "white"}
                  turnColor={currentTurn}
                  lastMove={lastMovePair}
                  movable={{
                    free: false,
                    color: isPlayerTurn
                      ? snapshot.player_color === "black"
                        ? "black"
                        : "white"
                      : undefined,
                    dests: isPlayerTurn ? legalDests : new Map(),
                    showDests: true,
                    events: {
                      after: handleBoardMove,
                    },
                  }}
                  drawable={{
                    enabled: true,
                    visible: true,
                    autoShapes: boardShapes,
                  }}
                />
              </Box>

              {pendingPromotion && (
                <Paper withBorder p="xs" radius="md">
                  <Group justify="space-between" align="center" wrap="wrap">
                    <Text size="xs" fw={600}>
                      Choisir la pièce de promotion :
                    </Text>
                    <Group gap="xs">
                      {PROMOTION_CHOICES.map((choice) => (
                        <Button
                          key={choice.uci}
                          size="xs"
                          variant="light"
                          onClick={() =>
                            void submitUciMove(
                              `${pendingPromotion.orig}${pendingPromotion.dest}${choice.uci}`,
                              false,
                            )
                          }
                        >
                          {choice.label}
                        </Button>
                      ))}
                      <Button
                        size="xs"
                        variant="subtle"
                        color="gray"
                        onClick={() => setPendingPromotion(null)}
                      >
                        Annuler
                      </Button>
                    </Group>
                  </Group>
                </Paper>
              )}
            </Stack>

            {/* Right column: Safety net, status, moves, actions */}
            <Stack gap="sm">
              {/* Session meta badges */}
              <Group gap={6} wrap="wrap">
                <Badge
                  size="sm"
                  variant="light"
                  color={snapshot.opponent_is_maia ? "teal" : "blue"}
                >
                  Adversaire : {snapshot.opponent_engine_name}
                  {snapshot.opponent_maia_elo ? ` (${snapshot.opponent_maia_elo})` : ""}
                </Badge>
                {snapshot.referee_engine_name && (
                  <Badge size="sm" variant="light" color="violet">
                    Arbitre : {snapshot.referee_engine_name}
                  </Badge>
                )}
                <Badge size="sm" variant="outline" color="gray">
                  Alertes : {snapshot.safety_net_triggers} · Écoutées :{" "}
                  {snapshot.safety_net_heeded} · Ignorées : {snapshot.safety_net_ignored}
                </Badge>
              </Group>

              {/* Safety Net Banner (STRICTLY invisible unless status === "safety_warning") */}
              {snapshot.status === "safety_warning" && snapshot.pending_warning && (
                <Alert
                  color="orange"
                  variant="light"
                  icon={<IconAlertTriangle size={18} />}
                  title={
                    snapshot.pending_warning.warning_title ??
                    "Filet de sécurité déclenché"
                  }
                >
                  <Stack gap="xs">
                    <Text size="xs">
                      {snapshot.pending_warning.warning_message}
                    </Text>

                    <Group gap={6} wrap="wrap">
                      {snapshot.pending_warning.matched_biases.map((bias) => {
                        const meta = getTagMeta(bias);
                        return (
                          <Badge key={bias} size="xs" variant="filled" color={meta.color}>
                            {meta.label}
                          </Badge>
                        );
                      })}
                      {snapshot.pending_warning.used_referee &&
                        snapshot.pending_warning.estimated_win_chance_loss !== null && (
                          <Badge size="xs" variant="light" color="red">
                            ~-{snapshot.pending_warning.estimated_win_chance_loss.toFixed(1)}%
                            WinChance
                          </Badge>
                        )}
                    </Group>

                    <Group gap="xs" mt={4}>
                      <Button
                        size="xs"
                        color="teal"
                        leftSection={<IconArrowBackUp size={14} />}
                        loading={takingBack}
                        onClick={() => void handleTakeback()}
                      >
                        Reconsidérer
                      </Button>
                      <Button
                        size="xs"
                        variant="outline"
                        color="orange"
                        loading={submittingMove}
                        disabled={!snapshot.pending_candidate_uci}
                        onClick={() => {
                          if (snapshot.pending_candidate_uci) {
                            void submitUciMove(snapshot.pending_candidate_uci, true);
                          }
                        }}
                      >
                        Jouer quand même
                      </Button>
                    </Group>
                  </Stack>
                </Alert>
              )}

              {/* Finished Session Summary */}
              {snapshot.status === "finished" && (
                <Paper withBorder p="md" radius="md">
                  <Stack gap="xs">
                    <Group justify="space-between" align="center" wrap="wrap">
                      <Group gap="xs">
                        <Badge
                          size="md"
                          variant="filled"
                          color={getResultMeta(snapshot.result ?? "draw").color}
                        >
                          {getResultMeta(snapshot.result ?? "draw").label}
                        </Badge>
                        <Text size="sm" fw={600}>
                          {getSparringTerminationLabel(snapshot.termination)}
                        </Text>
                      </Group>
                    </Group>

                    <Text size="xs" c="dimmed">
                      Discipline filet de sécurité : {snapshot.safety_net_triggers} alerte(s),{" "}
                      {snapshot.safety_net_heeded} écoutée(s), {snapshot.safety_net_ignored}{" "}
                      ignorée(s).
                    </Text>

                    <Group gap="xs" mt={4}>
                      <Button
                        size="xs"
                        leftSection={<IconExternalLink size={14} />}
                        loading={openingReviewId === snapshot.session_id}
                        onClick={() =>
                          void handleOpenInBoard({
                            id: snapshot.session_id,
                            startFen: snapshot.start_fen,
                            movesUci: snapshot.moves_uci,
                            playerColor: snapshot.player_color,
                            opponentEngineName: snapshot.opponent_engine_name,
                            scenarioTitle: snapshot.scenario_title,
                            result: snapshot.result,
                          })
                        }
                      >
                        Analyser la partie avec le Coach
                      </Button>
                      <Button
                        size="xs"
                        variant="default"
                        onClick={() => {
                          setSnapshot(null);
                          setSetupCollapsed(false);
                        }}
                      >
                        Nouveau sparring
                      </Button>
                    </Group>
                  </Stack>
                </Paper>
              )}

              {/* Live Action Controls */}
              {snapshot.status !== "finished" && (
                <Group gap="xs" wrap="wrap">
                  <Button
                    size="xs"
                    variant="default"
                    leftSection={<IconArrowBackUp size={14} />}
                    loading={takingBack}
                    disabled={submittingMove || finishing}
                    onClick={() => void handleTakeback()}
                  >
                    Annuler le coup
                  </Button>
                  <Button
                    size="xs"
                    variant="light"
                    color="teal"
                    leftSection={<IconCheck size={14} />}
                    loading={finishing}
                    disabled={submittingMove || takingBack}
                    onClick={() => void handleFinish("complete_drill")}
                  >
                    Terminer le drill
                  </Button>
                  <Button
                    size="xs"
                    variant="light"
                    color="red"
                    leftSection={<IconFlag size={14} />}
                    loading={finishing}
                    disabled={submittingMove || takingBack}
                    onClick={() => void handleFinish("resign")}
                  >
                    Abandonner
                  </Button>
                </Group>
              )}

              {/* Move List */}
              <Paper withBorder p="sm" radius="md">
                <Stack gap={6}>
                  <Text size="xs" fw={600} c="dimmed" tt="uppercase">
                    Coups joués ({snapshot.moves_san.length})
                  </Text>
                  {moveRows.length === 0 ? (
                    <Text size="xs" c="dimmed">
                      Jouez votre premier coup sur l&apos;échiquier.
                    </Text>
                  ) : (
                    <Group gap="xs" wrap="wrap">
                      {moveRows.map((row) => (
                        <Code key={row.num} fz="xs">
                          {row.num}. {row.white}
                          {row.black ? ` ${row.black}` : ""}
                        </Code>
                      ))}
                    </Group>
                  )}
                </Stack>
              </Paper>
            </Stack>
          </SimpleGrid>
        </Paper>
      )}

      {/* History & Discipline KPIs */}
      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" align="center">
            <Group gap="xs">
              <IconHistory size={16} />
              <Title order={5}>Historique de sparring</Title>
            </Group>
            <Button
              size="xs"
              variant="subtle"
              leftSection={<IconRefresh size={13} />}
              loading={loadingHistory}
              onClick={() => void mutateHistory()}
            >
              Rafraîchir
            </Button>
          </Group>

          {historyStats && (
            <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm">
              <HistoryKpi
                label="Sessions"
                value={String(historyStats.total_sessions)}
              />
              <HistoryKpi
                label="V / N / D"
                value={`${historyStats.wins} / ${historyStats.draws} / ${historyStats.losses}`}
              />
              <HistoryKpi
                label="Alertes filet"
                value={`${historyStats.total_heeded} / ${historyStats.total_triggers}`}
              />
              <HistoryKpi
                label="Taux d'écoute"
                value={
                  historyStats.total_triggers > 0
                    ? `${historyStats.heeded_rate_pct.toFixed(0)}%`
                    : "—"
                }
                accent={
                  historyStats.total_triggers > 0
                    ? historyStats.heeded_rate_pct >= 75
                      ? "teal"
                      : "orange"
                    : undefined
                }
              />
            </SimpleGrid>
          )}

          {historySessions.length === 0 ? (
            <Text size="xs" c="dimmed">
              Aucune session de sparring enregistrée pour le moment.
            </Text>
          ) : (
            <Table.ScrollContainer minWidth={680}>
              <Table striped highlightOnHover verticalSpacing="xs">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>Date</Table.Th>
                    <Table.Th>Scénario</Table.Th>
                    <Table.Th>Adversaire</Table.Th>
                    <Table.Th>Résultat</Table.Th>
                    <Table.Th>Filet</Table.Th>
                    <Table.Th ta="right">Action</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {historySessions.map((sess) => {
                    const resMeta = getResultMeta(sess.result);
                    const isOpening = openingReviewId === sess.id;
                    return (
                      <Table.Tr key={sess.id}>
                        <Table.Td>
                          <Text size="xs">{formatCoachDate(sess.started_at)}</Text>
                        </Table.Td>
                        <Table.Td maw={260}>
                          <Text size="xs" fw={500} truncate>
                            {sess.scenario_title}
                          </Text>
                        </Table.Td>
                        <Table.Td>
                          <Group gap={4} wrap="nowrap">
                            <Text size="xs">{sess.opponent_engine_name}</Text>
                            {sess.opponent_is_maia && (
                              <Badge size="xs" variant="light" color="teal">
                                Maia
                              </Badge>
                            )}
                          </Group>
                        </Table.Td>
                        <Table.Td>
                          <Badge size="xs" variant="light" color={resMeta.color}>
                            {resMeta.label}
                          </Badge>
                        </Table.Td>
                        <Table.Td>
                          <Text size="xs">
                            {sess.safety_net_triggers > 0
                              ? `${sess.safety_net_heeded}/${sess.safety_net_triggers} écoutées`
                              : "0 alerte"}
                          </Text>
                        </Table.Td>
                        <Table.Td ta="right">
                          <Button
                            size="xs"
                            variant="default"
                            leftSection={<IconExternalLink size={13} />}
                            loading={isOpening}
                            disabled={Boolean(openingReviewId && !isOpening)}
                            onClick={() =>
                              void handleOpenInBoard({
                                id: sess.id,
                                startFen: sess.start_fen,
                                movesUci: sess.moves_uci,
                                playerColor: sess.player_color,
                                opponentEngineName: sess.opponent_engine_name,
                                scenarioTitle: sess.scenario_title,
                                result: sess.result,
                              })
                            }
                          >
                            Analyser sur l&apos;échiquier
                          </Button>
                        </Table.Td>
                      </Table.Tr>
                    );
                  })}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          )}
        </Stack>
      </Paper>
    </Stack>
  );
}
