import type { DrawShape } from "@lichess-org/chessground/draw";
import {
  Alert,
  Badge,
  Button,
  Code,
  Divider,
  Drawer,
  Group,
  Loader,
  Paper,
  ScrollArea,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconCheck,
  IconCopy,
  IconExternalLink,
  IconRefresh,
  IconSparkles,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useSetAtom } from "jotai";
import { useEffect, useRef, useState } from "react";
import useSWR from "swr";
import { commands } from "@/bindings";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { unwrap } from "@/utils/unwrap";
import { CoachMarkdown } from "./CoachMarkdown";
import { openRepertoireLineInBoardTab } from "./coachRepertoireUtils";

export interface RepertoireSheetTarget {
  fen: string;
  playerColor: string;
  lineSan: string;
  openingEco: string | null;
  openingName: string | null;
  commonOpponentReplies: string[];
  shapes?: DrawShape[];
}

interface CoachRepertoireSheetDrawerProps {
  opened: boolean;
  onClose: () => void;
  target: RepertoireSheetTarget | null;
  playerName: string;
}

export function CoachRepertoireSheetDrawer({
  opened,
  onClose,
  target,
  playerName,
}: CoachRepertoireSheetDrawerProps) {
  const navigate = useNavigate();
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);

  const [regenerating, setRegenerating] = useState(false);
  const [regenError, setRegenError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [openingBoard, setOpeningBoard] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const trimmedPlayer = playerName.trim();
  const repliesSignature = target ? target.commonOpponentReplies.join(",") : "";

  const swrKey =
    opened && target
      ? [
          "coach-repertoire-sheet",
          target.fen,
          target.playerColor,
          target.lineSan,
          target.openingEco ?? "",
          target.openingName ?? "",
          repliesSignature,
          trimmedPlayer,
        ]
      : null;

  const {
    data: sheet = null,
    error: fetchErr,
    isLoading,
    mutate,
  } = useSWR(
    swrKey,
    async () => {
      if (!target) return null;
      return unwrap(
        await commands.coachGenerateRepertoireSheet({
          fen: target.fen,
          player_color: target.playerColor,
          line_san: target.lineSan,
          opening_eco: target.openingEco,
          opening_name: target.openingName,
          common_opponent_replies: target.commonOpponentReplies,
          player_name: trimmedPlayer || null,
          force_regenerate: false,
        }),
      );
    },
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
    },
  );

  const fetchError = fetchErr
    ? fetchErr instanceof Error
      ? fetchErr.message
      : String(fetchErr)
    : null;
  const activeError = regenError ?? fetchError;

  const handleRegenerate = async () => {
    if (!target || regenerating) return;
    setRegenerating(true);
    setRegenError(null);
    try {
      const fresh = unwrap(
        await commands.coachGenerateRepertoireSheet({
          fen: target.fen,
          player_color: target.playerColor,
          line_san: target.lineSan,
          opening_eco: target.openingEco,
          opening_name: target.openingName,
          common_opponent_replies: target.commonOpponentReplies,
          player_name: trimmedPlayer || null,
          force_regenerate: true,
        }),
      );
      await mutate(fresh, { revalidate: false });
    } catch (err) {
      setRegenError(err instanceof Error ? err.message : String(err));
    } finally {
      setRegenerating(false);
    }
  };

  const handleCopyMarkdown = async () => {
    if (!sheet) return;
    try {
      await navigator.clipboard.writeText(sheet.sheet_md);
      setCopiedKey(sheet.sheet_key);
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = setTimeout(() => {
        setCopiedKey(null);
      }, 2000);
    } catch {
      // Ignore clipboard permission errors in restricted contexts
    }
  };

  const handleOpenOnBoard = async () => {
    if (!target || openingBoard) return;
    setOpeningBoard(true);
    try {
      await openRepertoireLineInBoardTab({
        lineSan: sheet?.line_san || target.lineSan,
        fen: sheet?.fen || target.fen,
        playerColor: sheet?.player_color || target.playerColor,
        playerName: trimmedPlayer || null,
        openingEco: sheet?.opening_eco ?? target.openingEco,
        openingName: sheet?.opening_name ?? target.openingName,
        shapes: target.shapes,
        setTabs,
        setActiveTab,
        navigateToBoard: () => navigate({ to: "/" }),
      });
      onClose();
    } finally {
      setOpeningBoard(false);
    }
  };

  const displayEco = sheet?.opening_eco ?? target?.openingEco ?? null;
  const displayName = sheet?.opening_name ?? target?.openingName ?? null;
  const displayLine = sheet?.line_san || target?.lineSan || "";
  const isBlack =
    (sheet?.player_color ?? target?.playerColor ?? "white")
      .trim()
      .toLowerCase() === "black";
  const isCopied = Boolean(sheet && copiedKey === sheet.sheet_key);

  return (
    <Drawer
      opened={opened}
      onClose={onClose}
      position="right"
      size="xl"
      title={
        <Group gap="xs" wrap="nowrap">
          <IconSparkles size={18} />
          <Title order={4}>Fiche d&apos;idées stratégiques</Title>
        </Group>
      }
      scrollAreaComponent={ScrollArea.Autosize}
    >
      {target && (
        <Stack gap="md">
          {/* Header summary */}
          <Paper withBorder p="sm" radius="md">
            <Stack gap="xs">
              <Group gap="xs" wrap="wrap" align="center">
                <Badge
                  size="sm"
                  variant={isBlack ? "filled" : "outline"}
                  color={isBlack ? "dark" : "gray"}
                >
                  {isBlack ? "Noirs" : "Blancs"}
                </Badge>
                {displayEco && (
                  <Badge size="sm" variant="light" color="blue" ff="monospace">
                    {displayEco}
                  </Badge>
                )}
                <Text fw={600} size="sm">
                  {displayName || "Position d'ouverture"}
                </Text>
              </Group>

              {displayLine && (
                <Code block fz="xs">
                  {displayLine}
                </Code>
              )}
            </Stack>
          </Paper>

          {/* Actions bar */}
          <Group gap="xs" wrap="wrap">
            <Button
              size="xs"
              variant="light"
              leftSection={<IconRefresh size={14} />}
              loading={regenerating}
              disabled={isLoading}
              onClick={() => void handleRegenerate()}
            >
              Régénérer
            </Button>
            <Button
              size="xs"
              variant="default"
              color={isCopied ? "teal" : undefined}
              leftSection={
                isCopied ? <IconCheck size={14} /> : <IconCopy size={14} />
              }
              disabled={!sheet || isLoading || regenerating}
              onClick={() => void handleCopyMarkdown()}
            >
              {isCopied ? "Copié !" : "Copier en Markdown"}
            </Button>
            <Button
              size="xs"
              variant="filled"
              leftSection={<IconExternalLink size={14} />}
              loading={openingBoard}
              onClick={() => void handleOpenOnBoard()}
            >
              Ouvrir sur l&apos;échiquier
            </Button>
          </Group>

          <Divider />

          {/* Error banner */}
          {activeError && (
            <Alert color="red" variant="light" title="Impossible de générer la fiche">
              <Text size="xs">{activeError}</Text>
            </Alert>
          )}

          {/* Loading state */}
          {(isLoading || regenerating) && (
            <Paper withBorder p="lg" radius="md">
              <Group gap="sm" align="center">
                <Loader size="sm" />
                <Stack gap={2}>
                  <Text size="sm" fw={500}>
                    {regenerating
                      ? "Régénération de la fiche en cours..."
                      : "Génération de la fiche d'idées..."}
                  </Text>
                  <Text size="xs" c="dimmed">
                    Extraction des faits structurels, plans typiques et pièges fréquents.
                  </Text>
                </Stack>
              </Group>
            </Paper>
          )}

          {/* Sheet result */}
          {sheet && !isLoading && !regenerating && (
            <Stack gap="sm">
              {/* Transparency badges */}
              <Group gap={6} wrap="wrap">
                <Badge size="xs" variant="light" color="gray" tt="none">
                  {sheet.provider_used} · {sheet.model_used}
                </Badge>
                {sheet.from_cache && (
                  <Badge size="xs" variant="light" color="blue">
                    Cache
                  </Badge>
                )}
                {sheet.used_fallback && (
                  <Badge size="xs" variant="light" color="orange">
                    Mode hors-ligne
                  </Badge>
                )}
                {sheet.repaired && (
                  <Badge size="xs" variant="light" color="teal">
                    Auto-réparé
                  </Badge>
                )}
              </Group>

              {/* Grounding warnings */}
              {sheet.grounding_warnings.length > 0 && (
                <Alert
                  color="yellow"
                  variant="light"
                  p="xs"
                  icon={<IconAlertTriangle size={15} />}
                >
                  <Stack gap={2}>
                    <Text size="xs" fw={600}>
                      Avertissements de vérification ({sheet.grounding_warnings.length})
                    </Text>
                    {sheet.grounding_warnings.map((warning, idx) => (
                      <Text key={`${warning}-${idx}`} size="xs">
                        • {warning}
                      </Text>
                    ))}
                  </Stack>
                </Alert>
              )}

              {/* Markdown body */}
              <Paper withBorder p="md" radius="md">
                <CoachMarkdown content={sheet.sheet_md} />
              </Paper>
            </Stack>
          )}
        </Stack>
      )}
    </Drawer>
  );
}
