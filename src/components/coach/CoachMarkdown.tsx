import { Code, List, Stack, Text, Title } from "@mantine/core";
import { Fragment } from "react";

export type MarkdownInline =
  | { type: "text"; text: string }
  | { type: "bold"; text: string }
  | { type: "italic"; text: string }
  | { type: "code"; text: string };

export type MarkdownBlock =
  | { type: "heading"; level: 1 | 2 | 3; inlines: MarkdownInline[] }
  | { type: "paragraph"; inlines: MarkdownInline[] }
  | { type: "bullet_list"; items: MarkdownInline[][] }
  | { type: "ordered_list"; items: MarkdownInline[][] };

const HEADING_RE = /^(#{1,6})\s+(.+)$/;
const BULLET_RE = /^[-*]\s+(.+)$/;
const ORDERED_RE = /^\d+\.\s+(.+)$/;

function pushTextToken(tokens: MarkdownInline[], text: string): void {
  if (!text) return;
  const last = tokens[tokens.length - 1];
  if (last && last.type === "text") {
    last.text += text;
  } else {
    tokens.push({ type: "text", text });
  }
}

/**
 * Pure inline tokenizer supporting `**bold**`, `*italic*`, and `` `code` ``.
 * Never interprets or unescapes HTML tags — raw HTML stays plain text.
 */
export function parseInlineMarkdown(input: string): MarkdownInline[] {
  const tokens: MarkdownInline[] = [];
  let i = 0;

  while (i < input.length) {
    const ch = input[i];

    // Inline code: `...`
    if (ch === "`") {
      const close = input.indexOf("`", i + 1);
      if (close > i + 1) {
        const inner = input.slice(i + 1, close);
        tokens.push({ type: "code", text: inner });
        i = close + 1;
        continue;
      }
      pushTextToken(tokens, ch);
      i += 1;
      continue;
    }

    // Bold: **...**
    if (ch === "*" && input[i + 1] === "*") {
      const close = input.indexOf("**", i + 2);
      if (close > i + 2) {
        const inner = input.slice(i + 2, close);
        if (inner.trim().length > 0) {
          tokens.push({ type: "bold", text: inner });
          i = close + 2;
          continue;
        }
      }
      pushTextToken(tokens, "**");
      i += 2;
      continue;
    }

    // Italic: *...* (must not open/close on whitespace, avoids matching `2 * 3 * 4`)
    if (ch === "*" && input[i + 1] !== "*" && input[i + 1] !== undefined && !/\s/.test(input[i + 1])) {
      let close = -1;
      for (let j = i + 1; j < input.length; j++) {
        if (input[j] === "*" && input[j - 1] !== "*" && input[j + 1] !== "*") {
          if (!/\s/.test(input[j - 1])) {
            close = j;
            break;
          }
        }
      }
      if (close > i + 1) {
        const inner = input.slice(i + 1, close);
        if (inner.trim().length > 0) {
          tokens.push({ type: "italic", text: inner });
          i = close + 1;
          continue;
        }
      }
      pushTextToken(tokens, ch);
      i += 1;
      continue;
    }

    // Plain text slice up to the next special marker
    let next = i + 1;
    while (next < input.length && input[next] !== "*" && input[next] !== "`") {
      next += 1;
    }
    pushTextToken(tokens, input.slice(i, next));
    i = next;
  }

  return tokens;
}

/**
 * Pure block parser for concise coach Markdown explanations.
 * Supports headings (`#`/`##`/`###`), paragraphs, bullet lists (`-`/`*`),
 * numbered lists (`1.`), and inline `**bold**`, `*italic*`, `` `code` ``.
 */
export function parseCoachMarkdown(markdown: string): MarkdownBlock[] {
  const normalized = markdown.replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  const blocks: MarkdownBlock[] = [];
  let paragraphLines: string[] = [];

  const flushParagraph = () => {
    if (paragraphLines.length === 0) return;
    const combined = paragraphLines.join(" ").trim();
    paragraphLines = [];
    if (combined.length > 0) {
      blocks.push({
        type: "paragraph",
        inlines: parseInlineMarkdown(combined),
      });
    }
  };

  let i = 0;
  while (i < lines.length) {
    const trimmed = lines[i].trim();

    if (trimmed.length === 0) {
      flushParagraph();
      i += 1;
      continue;
    }

    const headingMatch = HEADING_RE.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      const level = Math.min(3, headingMatch[1].length) as 1 | 2 | 3;
      blocks.push({
        type: "heading",
        level,
        inlines: parseInlineMarkdown(headingMatch[2].trim()),
      });
      i += 1;
      continue;
    }

    const bulletMatch = BULLET_RE.exec(trimmed);
    if (bulletMatch) {
      flushParagraph();
      const items: MarkdownInline[][] = [];
      while (i < lines.length) {
        const match = BULLET_RE.exec(lines[i].trim());
        if (!match) break;
        items.push(parseInlineMarkdown(match[1].trim()));
        i += 1;
      }
      blocks.push({ type: "bullet_list", items });
      continue;
    }

    const orderedMatch = ORDERED_RE.exec(trimmed);
    if (orderedMatch) {
      flushParagraph();
      const items: MarkdownInline[][] = [];
      while (i < lines.length) {
        const match = ORDERED_RE.exec(lines[i].trim());
        if (!match) break;
        items.push(parseInlineMarkdown(match[1].trim()));
        i += 1;
      }
      blocks.push({ type: "ordered_list", items });
      continue;
    }

    paragraphLines.push(trimmed);
    i += 1;
  }

  flushParagraph();
  return blocks;
}

function renderInlines(inlines: MarkdownInline[], keyPrefix: string) {
  return inlines.map((token, idx) => {
    const key = `${keyPrefix}-${idx}`;
    switch (token.type) {
      case "bold":
        return (
          <Text key={key} span fw={700} inherit>
            {token.text}
          </Text>
        );
      case "italic":
        return (
          <Text key={key} span fs="italic" inherit>
            {token.text}
          </Text>
        );
      case "code":
        return (
          <Code key={key} fz="xs">
            {token.text}
          </Code>
        );
      case "text":
        return <Fragment key={key}>{token.text}</Fragment>;
    }
  });
}

export function CoachMarkdown({ content }: { content: string }) {
  const blocks = parseCoachMarkdown(content);

  if (blocks.length === 0) {
    return null;
  }

  return (
    <Stack gap="xs">
      {blocks.map((block, blockIdx) => {
        const blockKey = `md-block-${blockIdx}`;
        switch (block.type) {
          case "heading": {
            const order = block.level === 1 ? 4 : block.level === 2 ? 5 : 6;
            const size = block.level === 1 ? "md" : "sm";
            return (
              <Title key={blockKey} order={order} size={size}>
                {renderInlines(block.inlines, blockKey)}
              </Title>
            );
          }
          case "paragraph":
            return (
              <Text key={blockKey} size="sm" lh={1.55}>
                {renderInlines(block.inlines, blockKey)}
              </Text>
            );
          case "bullet_list":
            return (
              <List key={blockKey} size="sm" spacing={4} withPadding type="unordered">
                {block.items.map((item, itemIdx) => {
                  const itemKey = `${blockKey}-li-${itemIdx}`;
                  return <List.Item key={itemKey}>{renderInlines(item, itemKey)}</List.Item>;
                })}
              </List>
            );
          case "ordered_list":
            return (
              <List key={blockKey} size="sm" spacing={4} withPadding type="ordered">
                {block.items.map((item, itemIdx) => {
                  const itemKey = `${blockKey}-oli-${itemIdx}`;
                  return <List.Item key={itemKey}>{renderInlines(item, itemKey)}</List.Item>;
                })}
              </List>
            );
        }
      })}
    </Stack>
  );
}
