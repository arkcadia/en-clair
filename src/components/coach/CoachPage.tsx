import {
  Alert,
  Badge,
  Button,
  Group,
  ScrollArea,
  Stack,
  Tabs,
  Text,
  ThemeIcon,
  Title,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import {
  IconBook,
  IconCards,
  IconChartBar,
  IconListDetails,
  IconRefresh,
  IconSchool,
  IconSettings,
  IconSwords,
} from "@tabler/icons-react";
import { useAtomValue } from "jotai";
import { useCallback, useEffect, useMemo, useState } from "react";
import useSWR from "swr";
import { commands } from "@/bindings";
import { sessionsAtom } from "@/state/atoms";
import { getDatabases, type SuccessDatabaseInfo } from "@/utils/db";
import { unwrap } from "@/utils/unwrap";
import { CoachBatchPanel } from "./CoachBatchPanel";
import {
  CoachDiagnosticView,
  type DiagnosticFiltersState,
  type MomentDrilldownFilter,
} from "./CoachDiagnosticView";
import { CoachLlmSettingsPanel } from "./CoachLlmSettingsPanel";
import {
  CoachMomentsList,
  DEFAULT_MOMENTS_FILTER,
  type MomentsFilterState,
} from "./CoachMomentsList";
import { CoachRepertoirePanel } from "./CoachRepertoirePanel";
import { inferPlayerEloFromPreview } from "./coachRepertoireUtils";
import { CoachSparringPanel } from "./CoachSparringPanel";
import { CoachSrsPanel } from "./CoachSrsPanel";

const STORAGE_PLAYER_KEY = "coach-active-player";
const STORAGE_DB_KEY = "coach-active-db";

function readStoredString(key: string): string | null {
  try {
    const val = localStorage.getItem(key);
    return val && val.trim() ? val : null;
  } catch {
    return null;
  }
}

export default function CoachPage() {
  const sessions = useAtomValue(sessionsAtom);

  const defaultSessionPlayer = useMemo(() => {
    for (const session of sessions ?? []) {
      if (session.lichess?.username) return session.lichess.username;
      if (session.chessCom?.username) return session.chessCom.username;
      if (session.player) return session.player;
    }
    return "";
  }, [sessions]);

  const [playerNameInput, setPlayerNameInput] = useState<string | null>(() =>
    readStoredString(STORAGE_PLAYER_KEY),
  );
  const [selectedDbInput, setSelectedDbInput] = useState<string | null>(() =>
    readStoredString(STORAGE_DB_KEY),
  );
  const [activeTab, setActiveTab] = useState<string>("diagnostic");
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [diagnosticFilters, setDiagnosticFilters] = useState<DiagnosticFiltersState>({
    sourceDb: null,
    timeClass: null,
    playerColor: null,
    lastNGames: null,
  });

  const [momentsFilter, setMomentsFilter] = useState<MomentsFilterState>(
    DEFAULT_MOMENTS_FILTER,
  );
  const [srsTagFilter, setSrsTagFilter] = useState<string | null>(null);

  const {
    data: allDatabases,
    isLoading: loadingDatabases,
    mutate: mutateDatabases,
  } = useSWR("coach-databases", getDatabases);

  const databases = useMemo(
    () =>
      (allDatabases ?? []).filter(
        (db): db is SuccessDatabaseInfo => db.type === "success",
      ),
    [allDatabases],
  );

  const playerName = playerNameInput ?? defaultSessionPlayer;
  const selectedDb = useMemo(() => {
    if (selectedDbInput && databases.some((db) => db.file === selectedDbInput)) {
      return selectedDbInput;
    }
    return databases[0]?.file ?? null;
  }, [databases, selectedDbInput]);

  // Persist user's last player & DB selection
  useEffect(() => {
    try {
      if (playerName.trim()) {
        localStorage.setItem(STORAGE_PLAYER_KEY, playerName.trim());
      }
    } catch {
      // Ignore storage quota / private mode issues
    }
  }, [playerName]);

  useEffect(() => {
    try {
      if (selectedDb) {
        localStorage.setItem(STORAGE_DB_KEY, selectedDb);
      }
    } catch {
      // Ignore storage errors
    }
  }, [selectedDb]);

  const {
    data: status = null,
    error: statusErr,
    mutate: mutateStatus,
  } = useSWR(
    ["coach-status", refreshNonce],
    async () => unwrap(await commands.coachGetStatus()),
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
      refreshInterval: (data) => (data?.batch_running ? 2000 : 0),
    },
  );
  const statusError = statusErr
    ? statusErr instanceof Error
      ? statusErr.message
      : String(statusErr)
    : null;

  const [debouncedPlayer] = useDebouncedValue(playerName.trim(), 250);

  const {
    data: report = null,
    error: reportErr,
    isLoading: reportLoading,
  } = useSWR(
    debouncedPlayer && !status?.batch_running
      ? [
          "coach-diagnostic",
          debouncedPlayer,
          diagnosticFilters.sourceDb,
          diagnosticFilters.timeClass,
          diagnosticFilters.playerColor,
          diagnosticFilters.lastNGames,
          refreshNonce,
        ]
      : null,
    async () =>
      unwrap(
        await commands.coachGetDiagnosticReport({
          player_name: debouncedPlayer,
          source_db: diagnosticFilters.sourceDb,
          time_class: diagnosticFilters.timeClass,
          player_color: diagnosticFilters.playerColor,
          last_n_games: diagnosticFilters.lastNGames,
        }),
      ),
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
    },
  );
  const reportError = reportErr
    ? reportErr instanceof Error
      ? reportErr.message
      : String(reportErr)
    : null;

  const { data: sourcePreview } = useSWR(
    selectedDb && debouncedPlayer
      ? ["coach-preview", selectedDb, debouncedPlayer]
      : null,
    async ([, dbPath, player]) =>
      unwrap(await commands.coachPreviewSourceGames(dbPath, player, 10)),
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
    },
  );

  const recentPlayerElo = useMemo(
    () => inferPlayerEloFromPreview(sourcePreview?.preview_games ?? []),
    [sourcePreview],
  );

  const { data: srsSummary, mutate: mutateSrsSummary } = useSWR(
    debouncedPlayer && !status?.batch_running
      ? ["coach-srs-due-badge", debouncedPlayer, diagnosticFilters.sourceDb, refreshNonce]
      : null,
    async () =>
      unwrap(
        await commands.coachGetSrsQueue({
          player_name: debouncedPlayer,
          source_db: diagnosticFilters.sourceDb,
          limit: 1,
          include_new: true,
        }),
      ),
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
      dedupingInterval: 15000,
    },
  );
  const srsDueNow = srsSummary?.stats.due_now ?? 0;

  const handleAnalysisFinished = useCallback((analyzedPlayer: string) => {
    if (analyzedPlayer.trim()) {
      setPlayerNameInput(analyzedPlayer.trim());
    }
    setRefreshNonce((n) => n + 1);
  }, []);

  const handleInspectMoments = useCallback((drilldown: MomentDrilldownFilter) => {
    setMomentsFilter({
      tag: drilldown.tag ?? null,
      phase: drilldown.phase ?? null,
      severity: drilldown.severity ?? null,
      openingEco: drilldown.openingEco ?? null,
      momentIds:
        drilldown.momentIds && drilldown.momentIds.length > 0
          ? drilldown.momentIds
          : null,
      momentIdsLabel: drilldown.momentIds?.length ? (drilldown.label ?? null) : null,
      sortBy: "loss_desc",
    });
    setActiveTab("moments");
  }, []);

  const handleTrainSrsTag = useCallback((tag: string | null) => {
    setSrsTagFilter(tag);
    setActiveTab("srs");
  }, []);

  const activeMomentsFilterCount =
    (momentsFilter.tag ? 1 : 0) +
    (momentsFilter.phase ? 1 : 0) +
    (momentsFilter.severity ? 1 : 0) +
    (momentsFilter.openingEco ? 1 : 0) +
    (momentsFilter.momentIds && momentsFilter.momentIds.length > 0 ? 1 : 0);

  return (
    <ScrollArea h="100%">
      <Stack p="md" gap="md" maw={1440} mx="auto" w="100%">
        {/* Header */}
        <Group justify="space-between" align="center" wrap="wrap">
          <Group gap="sm">
            <ThemeIcon size="lg" radius="md" variant="light" color="blue">
              <IconSchool size={20} />
            </ThemeIcon>
            <Stack gap={0}>
              <Title order={2}>Coach</Title>
              <Text size="xs" c="dimmed">
                Diagnostic des biais récurrents, gestion du temps, tilt et moments critiques
              </Text>
            </Stack>
          </Group>

          <Button
            variant="default"
            size="xs"
            leftSection={<IconRefresh size={14} />}
            onClick={() => {
              void mutateDatabases();
              setRefreshNonce((n) => n + 1);
            }}
          >
            Rafraîchir
          </Button>
        </Group>

        {statusError && (
          <Alert color="red" title="Erreur d'initialisation de coach.duckdb">
            <Text size="sm">{statusError}</Text>
          </Alert>
        )}

        {/* Batch analysis runner panel */}
        <CoachBatchPanel
          status={status}
          databases={databases}
          loadingDatabases={loadingDatabases}
          playerName={playerName}
          onPlayerNameChange={setPlayerNameInput}
          selectedDb={selectedDb}
          onSelectedDbChange={setSelectedDbInput}
          onRefreshDatabases={() => void mutateDatabases()}
          onStatusRefresh={() => void mutateStatus()}
          onAnalysisFinished={handleAnalysisFinished}
        />

        {/* Diagnostic & Critical Moments Tabs */}
        <Tabs value={activeTab} onChange={(val) => setActiveTab(val ?? "diagnostic")}>
          <Tabs.List mb="md">
            <Tabs.Tab value="diagnostic" leftSection={<IconChartBar size={15} />}>
              Diagnostic
            </Tabs.Tab>
            <Tabs.Tab
              value="moments"
              leftSection={<IconListDetails size={15} />}
              rightSection={
                activeMomentsFilterCount > 0 ? (
                  <Badge size="xs" variant="filled" color="blue" circle>
                    {activeMomentsFilterCount}
                  </Badge>
                ) : report && report.overview.total_critical_moments > 0 ? (
                  <Badge size="xs" variant="light" color="gray">
                    {report.overview.total_critical_moments}
                  </Badge>
                ) : null
              }
            >
              Moments critiques
            </Tabs.Tab>
            <Tabs.Tab
              value="srs"
              leftSection={<IconCards size={15} />}
              rightSection={
                srsDueNow > 0 ? (
                  <Badge size="xs" variant="filled" color="teal">
                    {srsDueNow}
                  </Badge>
                ) : null
              }
            >
              Entraînement SRS
            </Tabs.Tab>
            <Tabs.Tab value="repertoire" leftSection={<IconBook size={15} />}>
              Répertoire
            </Tabs.Tab>
            <Tabs.Tab value="sparring" leftSection={<IconSwords size={15} />}>
              Sparring
            </Tabs.Tab>
            <Tabs.Tab value="settings" leftSection={<IconSettings size={15} />}>
              Réglages IA
            </Tabs.Tab>
          </Tabs.List>

          <Tabs.Panel value="diagnostic">
            <CoachDiagnosticView
              playerName={playerName}
              databases={databases}
              filters={diagnosticFilters}
              onFiltersChange={setDiagnosticFilters}
              report={report}
              loading={reportLoading}
              error={reportError}
              onInspectMoments={handleInspectMoments}
              onTrainSrsTag={handleTrainSrsTag}
            />
          </Tabs.Panel>

          <Tabs.Panel value="moments">
            <CoachMomentsList
              playerName={playerName}
              sourceDb={diagnosticFilters.sourceDb}
              filter={momentsFilter}
              onFilterChange={setMomentsFilter}
              refreshNonce={refreshNonce}
            />
          </Tabs.Panel>

          <Tabs.Panel value="srs">
            <CoachSrsPanel
              playerName={playerName}
              sourceDb={diagnosticFilters.sourceDb}
              tagFilter={srsTagFilter}
              onTagFilterChange={setSrsTagFilter}
              refreshNonce={refreshNonce}
              onDeckChanged={() => {
                void mutateSrsSummary();
              }}
            />
          </Tabs.Panel>

          <Tabs.Panel value="repertoire">
            <CoachRepertoirePanel
              playerName={playerName}
              databases={databases}
              defaultSourceDb={diagnosticFilters.sourceDb ?? selectedDb}
              playerElo={recentPlayerElo}
              refreshNonce={refreshNonce}
            />
          </Tabs.Panel>

          <Tabs.Panel value="sparring">
            <CoachSparringPanel
              playerName={playerName}
              sourceDb={diagnosticFilters.sourceDb ?? selectedDb}
              refreshNonce={refreshNonce}
            />
          </Tabs.Panel>

          <Tabs.Panel value="settings">
            <CoachLlmSettingsPanel />
          </Tabs.Panel>
        </Tabs>
      </Stack>
    </ScrollArea>
  );
}
