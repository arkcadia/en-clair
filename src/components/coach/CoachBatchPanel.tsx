import {
  Alert,
  Autocomplete,
  Badge,
  Button,
  Checkbox,
  Collapse,
  Group,
  NumberInput,
  Paper,
  Progress,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Text,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import {
  IconAlertTriangle,
  IconChevronDown,
  IconChevronUp,
  IconCpu,
  IconDatabase,
  IconPlayerPlay,
  IconPlayerStop,
  IconRefresh,
  IconTags,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { Channel } from "@tauri-apps/api/core";
import { useAtomValue } from "jotai";
import { useMemo, useState } from "react";
import useSWR from "swr";
import {
  commands,
  type CoachBatchProgress,
  type CoachBatchSummary,
  type CoachStatus,
  type EngineOption,
  type GoMode,
} from "@/bindings";
import { enginesAtom, sessionsAtom } from "@/state/atoms";
import type { SuccessDatabaseInfo } from "@/utils/db";
import type { LocalEngine } from "@/utils/engines";
import { unwrap } from "@/utils/unwrap";
import { formatSourceDbName } from "./coachUtils";

interface CoachBatchPanelProps {
  status: CoachStatus | null;
  databases: SuccessDatabaseInfo[];
  loadingDatabases: boolean;
  playerName: string;
  onPlayerNameChange: (name: string) => void;
  selectedDb: string | null;
  onSelectedDbChange: (dbPath: string | null) => void;
  onRefreshDatabases: () => void;
  onStatusRefresh: () => void;
  onAnalysisFinished: (playerName: string, sourceDb: string | null) => void;
}

type SearchModeKind = "Depth" | "Time";

function buildEngineOptions(engine: LocalEngine): EngineOption[] {
  if (!engine.settings) return [];
  return engine.settings
    .filter(
      (opt) =>
        opt.value !== null &&
        opt.value !== undefined &&
        opt.name.toLowerCase() !== "multipv",
    )
    .map((opt) => ({
      name: opt.name,
      value: String(opt.value),
    }));
}

export function CoachBatchPanel({
  status,
  databases,
  loadingDatabases,
  playerName,
  onPlayerNameChange,
  selectedDb,
  onSelectedDbChange,
  onRefreshDatabases,
  onStatusRefresh,
  onAnalysisFinished,
}: CoachBatchPanelProps) {
  const navigate = useNavigate();
  const engines = useAtomValue(enginesAtom);
  const sessions = useAtomValue(sessionsAtom);

  const localEngines = useMemo(
    () =>
      (engines ?? []).filter(
        (e): e is LocalEngine => e.type === "local" && Boolean(e.path),
      ),
    [engines],
  );

  const playerSuggestions = useMemo(() => {
    const names = new Set<string>();
    for (const session of sessions ?? []) {
      if (session.lichess?.username) names.add(session.lichess.username);
      if (session.chessCom?.username) names.add(session.chessCom.username);
      if (session.player) names.add(session.player);
    }
    return Array.from(names);
  }, [sessions]);

  const hasAnalyzedGames = (status?.analyzed_games_count ?? 0) > 0;
  const [manualOpened, setManualOpened] = useState<boolean | null>(null);
  const opened = manualOpened ?? !hasAnalyzedGames;

  const [selectedEngineId, setSelectedEngineId] = useState<string | null>(null);
  const [searchMode, setSearchMode] = useState<SearchModeKind>("Depth");
  const [depth, setDepth] = useState<number>(14);
  const [timeMs, setTimeMs] = useState<number>(500);
  const [maxGames, setMaxGames] = useState<string>("50");
  const [forceReanalyze, setForceReanalyze] = useState(false);

  const [running, setRunning] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [reclassifying, setReclassifying] = useState(false);
  const [progress, setProgress] = useState<CoachBatchProgress | null>(null);
  const [lastSummary, setLastSummary] = useState<CoachBatchSummary | null>(null);
  const [reclassifyMessage, setReclassifyMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [debouncedPlayer] = useDebouncedValue(playerName.trim(), 300);

  const activeEngineId = useMemo(() => {
    if (selectedEngineId && localEngines.some((e) => e.id === selectedEngineId)) {
      return selectedEngineId;
    }
    const preferred =
      localEngines.find((e) => e.name.toLowerCase().includes("stockfish")) ?? localEngines[0];
    return preferred?.id ?? null;
  }, [localEngines, selectedEngineId]);

  const selectedEngine = useMemo(
    () => localEngines.find((e) => e.id === activeEngineId) ?? null,
    [localEngines, activeEngineId],
  );

  const {
    data: preview,
    error: previewErr,
    isLoading: previewLoading,
  } = useSWR(
    selectedDb && debouncedPlayer ? ["coach-preview", selectedDb, debouncedPlayer] : null,
    async ([, dbPath, player]) =>
      unwrap(await commands.coachPreviewSourceGames(dbPath, player, 10)),
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
    },
  );

  const previewError = previewErr
    ? previewErr instanceof Error
      ? previewErr.message
      : String(previewErr)
    : null;

  const dbSelectData = useMemo(
    () =>
      databases.map((db) => ({
        value: db.file,
        label: `${db.title || formatSourceDbName(db.file)} (${db.game_count} parties)`,
      })),
    [databases],
  );

  const engineSelectData = useMemo(
    () =>
      localEngines.map((e) => ({
        value: e.id,
        label: e.version ? `${e.name} (${e.version})` : e.name,
      })),
    [localEngines],
  );

  const clockCoverageInPreview = useMemo(() => {
    if (!preview || preview.preview_games.length === 0) return null;
    const withClocks = preview.preview_games.filter((g) => g.has_clocks).length;
    const total = preview.preview_games.length;
    return {
      withClocks,
      total,
      pct: Math.round((withClocks / total) * 100),
    };
  }, [preview]);

  const handleRunBatch = async () => {
    const trimmedPlayer = playerName.trim();
    if (!selectedDb || !trimmedPlayer || !selectedEngine) return;

    setRunning(true);
    setCancelling(false);
    setErrorMessage(null);
    setLastSummary(null);
    setReclassifyMessage(null);
    setProgress(null);

    const goMode: GoMode =
      searchMode === "Depth"
        ? { t: "Depth", c: Math.max(1, Math.round(depth)) }
        : { t: "Time", c: Math.max(50, Math.round(timeMs)) };

    const channel = new Channel<CoachBatchProgress>();
    channel.onmessage = (msg) => {
      setProgress(msg);
    };

    try {
      const res = await commands.coachRunBatchAnalysis(
        {
          source_db: selectedDb,
          player_name: trimmedPlayer,
          engine_path: selectedEngine.path,
          engine_name: selectedEngine.name,
          engine_options: buildEngineOptions(selectedEngine),
          go_mode: goMode,
          max_games: maxGames === "all" ? null : Number(maxGames),
          force_reanalyze: forceReanalyze,
          multipv: 1,
        },
        channel,
      );

      if (res.status === "ok") {
        setLastSummary(res.data);
        onAnalysisFinished(trimmedPlayer, selectedDb);
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
      setCancelling(false);
    }
  };

  const isBackendRunning = Boolean(status?.batch_running);
  const isRunning = running || isBackendRunning;

  const handleCancelBatch = async () => {
    setCancelling(true);
    try {
      const res = await commands.coachCancelBatchAnalysis();
      if (res.status === "error") {
        setErrorMessage(res.error);
      }
      onStatusRefresh();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      if (!running) {
        setCancelling(false);
      }
    }
  };

  const handleReclassify = async () => {
    setReclassifying(true);
    setErrorMessage(null);
    setReclassifyMessage(null);
    try {
      const trimmed = playerName.trim();
      const res = await commands.coachReclassifyMoments(trimmed ? trimmed : null);
      if (res.status === "ok") {
        setReclassifyMessage(
          `${res.data} moment${res.data > 1 ? "s" : ""} critique${res.data > 1 ? "s" : ""} reclassifié${res.data > 1 ? "s" : ""} sans relancer le moteur.`,
        );
        onAnalysisFinished(trimmed || playerName, selectedDb);
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setReclassifying(false);
    }
  };

  const canStart =
    !isRunning &&
    Boolean(selectedDb) &&
    Boolean(playerName.trim()) &&
    Boolean(selectedEngine);

  const gameProgressPct =
    progress && progress.total_games > 0
      ? Math.min(100, Math.round((progress.completed_games / progress.total_games) * 100))
      : 0;

  const plyProgressPct =
    progress && progress.total_plies > 0
      ? Math.min(100, Math.round((progress.current_ply / progress.total_plies) * 100))
      : 0;

  return (
    <Paper withBorder radius="md" p="md">
      <Stack gap="sm">
        <Group justify="space-between" align="center" wrap="wrap">
          <Group gap="sm">
            <Text fw={600} size="sm">
              Analyse batch incrémentale
            </Text>
            {status && (
              <Group gap="xs">
                <Badge variant="light" color="blue" size="sm">
                  {status.analyzed_games_count} parties en base
                </Badge>
                <Badge variant="light" color="orange" size="sm">
                  {status.critical_moments_count} moments critiques
                </Badge>
              </Group>
            )}
            {isRunning && (
              <Badge color="teal" variant="filled" size="sm">
                Analyse en cours
              </Badge>
            )}
          </Group>
          <Button
            variant="subtle"
            size="xs"
            rightSection={opened ? <IconChevronUp size={14} /> : <IconChevronDown size={14} />}
            onClick={() => setManualOpened(!opened)}
          >
            {opened ? "Replier" : "Configurer / Lancer"}
          </Button>
        </Group>

        <Collapse expanded={opened || isRunning}>
          <Stack gap="md" pt="xs">
            {localEngines.length === 0 && (
              <Alert
                color="yellow"
                icon={<IconAlertTriangle size={16} />}
                title="Aucun moteur UCI local configuré"
              >
                <Group justify="space-between" align="center" wrap="wrap" gap="sm">
                  <Text size="sm">
                    Ajoutez Stockfish (ou un autre moteur UCI local) pour lancer l&apos;analyse
                    batch de vos parties.
                  </Text>
                  <Button
                    size="xs"
                    variant="light"
                    leftSection={<IconCpu size={14} />}
                    onClick={() => void navigate({ to: "/engines" })}
                  >
                    Configurer un moteur
                  </Button>
                </Group>
              </Alert>
            )}

            {!loadingDatabases && databases.length === 0 && (
              <Alert
                color="blue"
                icon={<IconDatabase size={16} />}
                title="Aucune base DuckDB disponible"
              >
                <Group justify="space-between" align="center" wrap="wrap" gap="sm">
                  <Text size="sm">
                    Importez ou convertissez une base de parties dans l&apos;onglet Bases de
                    données pour commencer.
                  </Text>
                  <Button
                    size="xs"
                    variant="light"
                    onClick={() => void navigate({ to: "/databases" })}
                  >
                    Ouvrir les bases
                  </Button>
                </Group>
              </Alert>
            )}

            <SimpleGrid cols={{ base: 1, md: 3 }} spacing="sm">
              <Select
                label="Base source (.duckdb)"
                placeholder={
                  loadingDatabases ? "Chargement des bases..." : "Sélectionner une base"
                }
                data={dbSelectData}
                value={selectedDb}
                onChange={onSelectedDbChange}
                disabled={isRunning || databases.length === 0}
                searchable
                rightSection={
                  <Button
                    variant="subtle"
                    size="compact-xs"
                    px={4}
                    onClick={(e) => {
                      e.stopPropagation();
                      onRefreshDatabases();
                    }}
                    title="Rafraîchir la liste des bases"
                  >
                    <IconRefresh size={14} />
                  </Button>
                }
              />

              <Autocomplete
                label="Joueur suivi"
                placeholder="Pseudo exact (Lichess / Chess.com)"
                data={playerSuggestions}
                value={playerName}
                onChange={onPlayerNameChange}
                disabled={isRunning}
              />

              <Select
                label="Moteur UCI local"
                placeholder="Sélectionner un moteur"
                data={engineSelectData}
                value={activeEngineId}
                onChange={setSelectedEngineId}
                disabled={isRunning || localEngines.length === 0}
              />
            </SimpleGrid>

            {/* Live source preview */}
            {selectedDb && debouncedPlayer && (
              <Group gap="xs" wrap="wrap">
                {previewLoading ? (
                  <Text size="xs" c="dimmed">
                    Vérification des parties de « {debouncedPlayer} »…
                  </Text>
                ) : previewError ? (
                  <Text size="xs" c="red">
                    Impossible de lire la base : {previewError}
                  </Text>
                ) : preview ? (
                  <>
                    <Badge
                      variant="light"
                      color={preview.total_player_games > 0 ? "teal" : "gray"}
                      size="sm"
                    >
                      {preview.total_player_games} partie
                      {preview.total_player_games > 1 ? "s" : ""} trouvée
                      {preview.total_player_games > 1 ? "s" : ""}
                    </Badge>
                    {clockCoverageInPreview && (
                      <Badge
                        variant="light"
                        color={clockCoverageInPreview.pct >= 50 ? "blue" : "yellow"}
                        size="sm"
                      >
                        Horloges [%clk] : {clockCoverageInPreview.withClocks}/
                        {clockCoverageInPreview.total} récentes ({clockCoverageInPreview.pct}%)
                      </Badge>
                    )}
                    {preview.preview_games.length > 0 && (
                      <Text size="xs" c="dimmed">
                        Dernière partie : {preview.preview_games[0].white} –{" "}
                        {preview.preview_games[0].black} ({preview.preview_games[0].decoded_plies}{" "}
                        demi-coups)
                      </Text>
                    )}
                  </>
                ) : null}
              </Group>
            )}

            <SimpleGrid
              cols={{ base: 1, sm: 2, md: 4 }}
              spacing="sm"
              style={{ alignItems: "end" }}
            >
              <Stack gap={4}>
                <Text size="xs" fw={500}>
                  Mode de recherche
                </Text>
                <SegmentedControl
                  size="xs"
                  value={searchMode}
                  onChange={(v) => setSearchMode(v as SearchModeKind)}
                  disabled={isRunning}
                  data={[
                    { label: "Profondeur", value: "Depth" },
                    { label: "Temps (ms)", value: "Time" },
                  ]}
                />
              </Stack>

              {searchMode === "Depth" ? (
                <NumberInput
                  label="Profondeur"
                  min={6}
                  max={30}
                  step={1}
                  value={depth}
                  onChange={(v) => setDepth(typeof v === "number" ? v : 14)}
                  disabled={isRunning}
                />
              ) : (
                <NumberInput
                  label="Temps par position (ms)"
                  min={100}
                  max={10000}
                  step={100}
                  value={timeMs}
                  onChange={(v) => setTimeMs(typeof v === "number" ? v : 500)}
                  disabled={isRunning}
                />
              )}

              <Select
                label="Nombre max de parties"
                value={maxGames}
                onChange={(v) => setMaxGames(v ?? "50")}
                disabled={isRunning}
                data={[
                  { value: "20", label: "20 parties" },
                  { value: "50", label: "50 parties" },
                  { value: "100", label: "100 parties" },
                  { value: "all", label: "Toutes les parties" },
                ]}
              />

              <Checkbox
                label="Forcer la réanalyse"
                checked={forceReanalyze}
                onChange={(e) => setForceReanalyze(e.currentTarget.checked)}
                disabled={isRunning}
                pb={6}
              />
            </SimpleGrid>

            <Group justify="space-between" align="center" wrap="wrap" gap="sm">
              <Group gap="sm">
                {!isRunning ? (
                  <Button
                    leftSection={<IconPlayerPlay size={16} />}
                    onClick={() => void handleRunBatch()}
                    disabled={!canStart}
                  >
                    Lancer l&apos;analyse
                  </Button>
                ) : (
                  <Button
                    color="red"
                    variant="light"
                    leftSection={<IconPlayerStop size={16} />}
                    onClick={() => void handleCancelBatch()}
                    loading={cancelling}
                  >
                    Annuler
                  </Button>
                )}

                <Button
                  variant="default"
                  leftSection={<IconTags size={16} />}
                  onClick={() => void handleReclassify()}
                  loading={reclassifying}
                  disabled={isRunning || (status?.critical_moments_count ?? 0) === 0}
                >
                  Reclassifier les tags
                </Button>
              </Group>

              {status && (
                <Text size="xs" c="dimmed">
                  Base Coach v{status.schema_version} · Batch plafonné (Hash ≤ 128 Mo, Threads ≤
                  50 % CPU)
                </Text>
              )}
            </Group>

            {/* Real-time progress */}
            {isRunning && (
              <Paper withBorder p="sm" radius="sm">
                <Stack gap="xs">
                  {isBackendRunning && !running ? (
                    <Text size="xs" c="dimmed">
                      Une analyse batch tourne actuellement en arrière-plan. Cliquez sur « Annuler »
                      pour stopper immédiatement le moteur.
                    </Text>
                  ) : (
                    <>
                      <Group justify="space-between">
                        <Text size="xs" fw={600}>
                          Parties : {progress?.completed_games ?? 0} / {progress?.total_games ?? 0}
                          {progress && progress.skipped_games > 0
                            ? ` (${progress.skipped_games} déjà analysées)`
                            : ""}
                        </Text>
                        <Text size="xs" c="dimmed">
                          {progress?.moments_found ?? 0} moment
                          {(progress?.moments_found ?? 0) > 1 ? "s" : ""} critique
                          {(progress?.moments_found ?? 0) > 1 ? "s" : ""} détecté
                          {(progress?.moments_found ?? 0) > 1 ? "s" : ""}
                        </Text>
                      </Group>
                      <Progress value={gameProgressPct} animated size="sm" />

                      {progress && progress.current_game_id !== null && (
                        <Stack gap={4}>
                          <Group justify="space-between">
                            <Text size="xs" c="dimmed">
                              Partie #{progress.current_game_id} — position {progress.current_ply} /{" "}
                              {progress.total_plies}
                            </Text>
                            <Text size="xs" c="dimmed">
                              {plyProgressPct}%
                            </Text>
                          </Group>
                          <Progress value={plyProgressPct} color="teal" size="xs" />
                        </Stack>
                      )}
                    </>
                  )}
                </Stack>
              </Paper>
            )}

            {/* Completion / Error banners */}
            {lastSummary && (
              <Alert
                color={lastSummary.cancelled ? "yellow" : "teal"}
                title={lastSummary.cancelled ? "Analyse interrompue" : "Analyse terminée"}
                withCloseButton
                onClose={() => setLastSummary(null)}
              >
                <Text size="sm">
                  {lastSummary.analyzed_games} partie{lastSummary.analyzed_games > 1 ? "s" : ""}{" "}
                  analysée{lastSummary.analyzed_games > 1 ? "s" : ""}, {lastSummary.skipped_games}{" "}
                  ignorée{lastSummary.skipped_games > 1 ? "s" : ""},{" "}
                  {lastSummary.moments_recorded} moment
                  {lastSummary.moments_recorded > 1 ? "s" : ""} enregistré
                  {lastSummary.moments_recorded > 1 ? "s" : ""}
                  {lastSummary.failed_games > 0
                    ? `, ${lastSummary.failed_games} en erreur`
                    : ""}{" "}
                  en {(Number(lastSummary.elapsed_ms) / 1000).toFixed(1)}s.
                </Text>
              </Alert>
            )}

            {reclassifyMessage && (
              <Alert
                color="blue"
                withCloseButton
                onClose={() => setReclassifyMessage(null)}
              >
                <Text size="sm">{reclassifyMessage}</Text>
              </Alert>
            )}

            {errorMessage && (
              <Alert
                color="red"
                title="Erreur Coach"
                withCloseButton
                onClose={() => setErrorMessage(null)}
              >
                <Text size="sm">{errorMessage}</Text>
              </Alert>
            )}
          </Stack>
        </Collapse>
      </Stack>
    </Paper>
  );
}
