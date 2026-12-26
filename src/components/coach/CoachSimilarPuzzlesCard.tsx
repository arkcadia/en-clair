import {
  Alert,
  Badge,
  Button,
  Group,
  NumberInput,
  Paper,
  Select,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import { IconChess, IconInfoCircle, IconPuzzle, IconSearch } from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useAtomValue, useSetAtom } from "jotai";
import { useMemo, useState } from "react";
import useSWR from "swr";
import { commands, type SimilarPuzzleItem } from "@/bindings";
import { activeTabAtom, selectedPuzzleDbAtom, tabsAtom } from "@/state/atoms";
import { formatThemeLabel } from "@/utils/format";
import { getPuzzleDatabases } from "@/utils/puzzles";
import { openSimilarPuzzleInBoardTab } from "./coachSrsUtils";
import { getTagMeta } from "./coachUtils";

interface CoachSimilarPuzzlesCardProps {
  tags: string[];
  defaultTargetRating?: number | null;
}

export function CoachSimilarPuzzlesCard({
  tags,
  defaultTargetRating = null,
}: CoachSimilarPuzzlesCardProps) {
  const navigate = useNavigate();
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const storedPuzzleDb = useAtomValue(selectedPuzzleDbAtom);

  const { data: puzzleDbs = [], isLoading: loadingDbs } = useSWR(
    "coach-puzzle-databases",
    getPuzzleDatabases,
  );

  const [selectedDbOverride, setSelectedDbOverride] = useState<string | null>(null);
  const [targetRating, setTargetRating] = useState<number | null>(defaultTargetRating);
  const [puzzles, setPuzzles] = useState<SimilarPuzzleItem[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [openingPuzzleId, setOpeningPuzzleId] = useState<number | null>(null);

  const activePuzzleDb = useMemo(() => {
    if (selectedDbOverride && puzzleDbs.some((db) => db.path === selectedDbOverride)) {
      return selectedDbOverride;
    }
    if (storedPuzzleDb && puzzleDbs.some((db) => db.path === storedPuzzleDb)) {
      return storedPuzzleDb;
    }
    return puzzleDbs[0]?.path ?? null;
  }, [puzzleDbs, selectedDbOverride, storedPuzzleDb]);

  const dbOptions = useMemo(
    () =>
      puzzleDbs.map((db) => ({
        value: db.path,
        label: `${db.title} (${db.puzzleCount} puzzles)`,
      })),
    [puzzleDbs],
  );

  const cleanTags = useMemo(
    () => Array.from(new Set(tags.map((t) => t.trim()).filter(Boolean))),
    [tags],
  );

  const handleFindPuzzles = async () => {
    if (!activePuzzleDb || cleanTags.length === 0) return;
    setSearching(true);
    setSearchError(null);
    try {
      const res = await commands.coachFindSimilarPuzzles({
        puzzle_db_path: activePuzzleDb,
        tags: cleanTags,
        target_rating: targetRating,
        rating_tolerance: 200,
        limit: 10,
      });
      if (res.status === "ok") {
        setPuzzles(res.data);
      } else {
        setPuzzles(null);
        setSearchError(res.error);
      }
    } catch (err) {
      setPuzzles(null);
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setSearching(false);
    }
  };

  const handleOpenPuzzle = async (puzzle: SimilarPuzzleItem) => {
    setOpeningPuzzleId(puzzle.id);
    try {
      await openSimilarPuzzleInBoardTab({
        puzzle,
        setTabs,
        setActiveTab,
        navigateToBoard: () => navigate({ to: "/" }),
      });
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpeningPuzzleId(null);
    }
  };

  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between" align="center" wrap="wrap">
          <Group gap="xs">
            <IconPuzzle size={16} />
            <Title order={5}>Renforcement par puzzles similaires</Title>
          </Group>
          {cleanTags.length > 0 && (
            <Group gap={6} wrap="wrap">
              {cleanTags.map((tag) => {
                const meta = getTagMeta(tag);
                return (
                  <Badge key={tag} size="xs" variant="light" color={meta.color}>
                    {meta.label}
                  </Badge>
                );
              })}
            </Group>
          )}
        </Group>

        {!loadingDbs && puzzleDbs.length === 0 ? (
          <Alert color="gray" icon={<IconInfoCircle size={16} />}>
            <Text size="xs">
              Aucune base de puzzles locale (<code>.duckdb</code>) n&apos;est installée. Vous
              pouvez en télécharger une depuis l&apos;onglet Puzzles d&apos;en-croissant pour
              renforcer vos motifs récurrents.
            </Text>
          </Alert>
        ) : (
          <>
            <Group align="end" gap="sm" wrap="wrap">
              <Select
                label="Base de puzzles"
                size="xs"
                w={260}
                data={dbOptions}
                value={activePuzzleDb}
                onChange={setSelectedDbOverride}
                disabled={loadingDbs || searching}
              />

              <NumberInput
                label="Elo cible (± 200)"
                placeholder="Tous Elos"
                size="xs"
                w={140}
                min={600}
                max={3200}
                step={50}
                value={targetRating ?? ""}
                onChange={(val) =>
                  setTargetRating(typeof val === "number" && Number.isFinite(val) ? val : null)
                }
                disabled={searching}
              />

              <Button
                size="xs"
                variant="light"
                leftSection={<IconSearch size={14} />}
                loading={searching}
                disabled={!activePuzzleDb || cleanTags.length === 0}
                onClick={() => void handleFindPuzzles()}
              >
                Trouver des puzzles similaires
              </Button>
            </Group>

            {cleanTags.length === 0 && (
              <Text size="xs" c="dimmed">
                Résolvez une carte avec des tags tactiques ou sélectionnez un filtre de tag pour
                rechercher des puzzles similaires.
              </Text>
            )}

            {searchError && (
              <Alert color="red" title="Erreur de recherche de puzzles">
                <Text size="xs">{searchError}</Text>
              </Alert>
            )}

            {puzzles !== null && puzzles.length === 0 && (
              <Text size="xs" c="dimmed">
                Aucun puzzle correspondant trouvé dans cette base pour ces tags
                {targetRating !== null ? ` autour de ${targetRating} Elo` : ""}.
              </Text>
            )}

            {puzzles && puzzles.length > 0 && (
              <Stack gap="xs">
                {puzzles.map((puzzle) => (
                  <Paper key={puzzle.id} withBorder p="xs" radius="sm">
                    <Group justify="space-between" align="center" wrap="wrap" gap="xs">
                      <Group gap="xs" wrap="wrap">
                        <Badge size="sm" variant="filled" color="blue">
                          Elo {puzzle.rating}
                        </Badge>
                        <Text size="xs" c="dimmed">
                          #{puzzle.id}
                        </Text>
                        {puzzle.matched_themes.map((theme) => (
                          <Badge key={theme} size="xs" variant="light" color="teal">
                            {formatThemeLabel(theme)}
                          </Badge>
                        ))}
                      </Group>

                      <Button
                        size="xs"
                        variant="subtle"
                        leftSection={<IconChess size={14} />}
                        loading={openingPuzzleId === puzzle.id}
                        onClick={() => void handleOpenPuzzle(puzzle)}
                      >
                        Ouvrir sur l&apos;échiquier
                      </Button>
                    </Group>
                  </Paper>
                ))}
              </Stack>
            )}
          </>
        )}
      </Stack>
    </Paper>
  );
}
