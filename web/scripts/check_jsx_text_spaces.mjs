// No JSX line break silently deletes the space between a value and the word after it.
//
// WHY THIS EXISTS
//
// JSX drops whitespace that contains a line break wherever it touches an expression or an element.
// So text wrapped after `{value}` renders glued to it. The calibration caption read
// "Widest deviation 0.644 at predicted 0.644against observed 0.000", which was measured on the
// deployed finance page in Round 74. The source looked right, with a line break where the space
// was meant to be. tsc and the build were green, and the caption is the chart's only text
// alternative, which a screen reader reads aloud as written.
//
// The authors who knew the rule left a space inside the next node instead (`<b> out of scope</b>`,
// `{cond ? " The live run..." : ""}`) or wrote `{" "}`. This check accepts all of those. It reports
// only text that meets an inline value across a line break with no space on either side. Text that
// opens with punctuation is left alone, because ", and" is meant to attach.
//
// HOW IT PARSES THE TSX: `rolldown/parseAst`, the Oxc parser Vite 8 builds the app with, already in
// the tree as a dependency of vite. Round 86, batch 45 ported this off the TypeScript compiler API:
// TypeScript 7, the native compiler (checked on 7.0.2 and 7.1.2), exports only `version` and
// `versionMajorMinor` and a default object with those two keys, so `ts.createSourceFile`,
// `ts.SyntaxKind` and the `ts.isX` predicates are all gone and this check
// could not run at all. Oxc's AST is ESTree-shaped, which is why the predicates below read
// `node.type` instead. The port was verified against the TypeScript version on the whole of
// web/src: the same files, the same text-node count and the same findings
// (tests/test_r86_jsx_spaces_port.py pins the count).
//
// Run: node web/scripts/check_jsx_text_spaces.mjs   (npm run check:jsx-spaces; CI gate)

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseAst } from "rolldown/parseAst";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SRC = join(WEB, "src");

/** Elements whose content flows inside a line, so a lost space shows. */
const INLINE = new Set(["a", "abbr", "b", "cite", "code", "dfn", "em", "i", "kbd", "mark", "q", "s",
  "small", "span", "strong", "sub", "sup", "time", "u", "var", "Link", "StageBadge", "ProvenanceBadge"]);
const PUNCT_START = /^[.,;:!?)\]'"’]/;

/** Set per file, so the helpers can quote source the way `node.getText()` did. */
let source = "";
const textOf = (n) => source.slice(n.start, n.end);

const isText = (n) => n?.type === "JSXText";
const isElement = (n) => n?.type === "JSXElement";
const isFragment = (n) => n?.type === "JSXFragment";
const isContainer = (n) => n?.type === "JSXExpressionContainer";
/** A container holding only a comment, `{/* ... *\/}`, renders nothing. */
const isEmptyContainer = (n) => isContainer(n) && n.expression?.type === "JSXEmptyExpression";

/** TypeScript's `JsxText.containsOnlyTriviaWhiteSpaces`: whitespace that JSX deletes, so it renders
 *  nothing. Whitespace WITHOUT a line break renders a real space and must survive this filter. */
const isWhitespaceOnly = (n) => isText(n) && n.value.trim() === "" && /[\r\n]/.test(n.value);

const tagOf = (n) => (isElement(n) ? textOf(n.openingElement.name) : null);

/** Renders nothing: an empty expression (a comment) or a literal null/false/"". */
function rendersNothing(e) {
  if (!e) return true;
  if (e.type === "JSXEmptyExpression") return true;
  if (e.type === "ParenthesizedExpression") return rendersNothing(e.expression);
  if (e.type === "Literal") return e.value === null || e.value === false || e.value === "";
  if (e.type === "Identifier") return e.name === "undefined";
  if (e.type === "TemplateLiteral") {
    return e.expressions.length === 0 && (e.quasis[0]?.value.cooked ?? "") === "";
  }
  return false;
}

/** Whether a node's rendered text begins (side 0) or ends (side 1) with a space that survives. */
function edgeSpace(n, side) {
  if (!n) return false;
  if (isText(n)) {
    return side === 0 ? /^[ \t]+\S/.test(n.value) : /\S[ \t]+$/.test(n.value);
  }
  if (isElement(n) || isFragment(n)) {
    const kids = renderedChildren(n);
    return edgeSpace(side === 0 ? kids[0] : kids[kids.length - 1], side);
  }
  if (isContainer(n)) return exprSpace(n.expression, side);
  return false;
}

function exprSpace(e, side) {
  if (!e || e.type === "JSXEmptyExpression") return false;
  if (e.type === "ParenthesizedExpression") return exprSpace(e.expression, side);
  if (e.type === "Literal" && typeof e.value === "string") {
    return side === 0 ? /^\s/.test(e.value) : /\s$/.test(e.value);
  }
  if (e.type === "TemplateLiteral") {
    const cooked = (q) => q?.value.cooked ?? "";
    return side === 0 ? /^\s/.test(cooked(e.quasis[0]))
      : /\s$/.test(cooked(e.quasis[e.quasis.length - 1]));
  }
  if (e.type === "ConditionalExpression") {
    return [e.consequent, e.alternate].every((b) => rendersNothing(b) || exprSpace(b, side));
  }
  if (e.type === "LogicalExpression" && e.operator === "&&") {
    return exprSpace(e.right, side);
  }
  if (isElement(e) || isFragment(e)) return edgeSpace(e, side);
  return false;
}

/** An inline value: an expression that renders something, or an inline element. */
function isInline(n) {
  if (!n) return false;
  if (isContainer(n)) return !rendersNothing(n.expression);
  const tag = tagOf(n);
  return tag !== null && INLINE.has(tag);
}

/** Comments and line-break-only whitespace render nothing, so the text meets whatever lies past
 *  them: `{value}` then a comment then text on the next line is the same defect. */
const renderedChildren = (node) =>
  node.children.filter((k) => !isWhitespaceOnly(k) && !isEmptyContainer(k));

function* tsxFiles(dir) {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) yield* tsxFiles(p);
    else if (e.name.endsWith(".tsx")) yield p;
  }
}

/** 1-based line of a byte offset, the way `getLineAndCharacterOfPosition(...).line + 1` read. */
const lineAt = (offset) => {
  let line = 1;
  for (let i = 0; i < offset && i < source.length; i += 1) if (source[i] === "\n") line += 1;
  return line;
};

/** TypeScript reported `node.getStart()`, which skips the node's leading trivia. A JSX text node
 *  begins at the line break after the value, so reporting its raw start named the line above the
 *  words that are actually glued. Skipping the whitespace reproduces the old line numbers. */
const reportStart = (n) => {
  let i = n.start;
  while (i < source.length && /\s/.test(source[i])) i += 1;
  return i;
};

const walk = (node, visit) => {
  if (!node || typeof node !== "object") return;
  if (Array.isArray(node)) {
    for (const n of node) walk(n, visit);
    return;
  }
  if (typeof node.type === "string") visit(node);
  for (const key of Object.keys(node)) {
    if (key === "type" || key === "start" || key === "end") continue;
    walk(node[key], visit);
  }
};

const found = [];
let texts = 0;
for (const file of tsxFiles(SRC)) {
  source = readFileSync(file, "utf8");
  const ast = parseAst(source, { lang: "tsx" });
  const where = (node) => `${relative(WEB, file)}:${lineAt(reportStart(node))}`;
  walk(ast, (node) => {
    if (!isElement(node) && !isFragment(node)) return;
    const kids = renderedChildren(node);
    kids.forEach((k, i) => {
      if (!isText(k)) return;
      texts += 1;
      const raw = k.value;
      const prev = kids[i - 1];
      const next = kids[i + 1];
      const after = raw.match(/^[ \t]*\n\s*(\S)/);
      if (after && !PUNCT_START.test(after[1]) && isInline(prev) && !edgeSpace(prev, 1)) {
        found.push(`${where(k)}: "${textOf(prev).slice(-30)}" runs into "${raw.trim().slice(0, 30)}"`);
      }
      if (/\S[ \t]*\n\s*$/.test(raw) && isInline(next) && !edgeSpace(next, 0)) {
        found.push(`${where(next)}: "${raw.trim().slice(-30)}" runs into "${textOf(next).slice(0, 30)}"`);
      }
      // Two text nodes in a row means a comment sat between them, on its own line: both sides are
      // trimmed at the line break and the words on either side are rendered touching.
      const nextLead = next && isText(next) && next.value.match(/^[ \t]*\n\s*(\S)/);
      if (nextLead && !PUNCT_START.test(nextLead[1]) && /\S[ \t]*\n\s*$/.test(raw)) {
        found.push(`${where(next)}: "${raw.trim().slice(-30)}" runs into "${next.value.trim().slice(0, 30)}" across a comment`);
      }
    });
  });
}

if (texts < 200) {
  console.error(`only ${texts} JSX text nodes examined - did web/src move? A scan of nothing passes.`);
  process.exit(1);
}
if (found.length) {
  console.error("JSX text that loses its space at a line break (it renders glued to the value):");
  for (const f of found) console.error(`  ${f}`);
  console.error("Write the space where it survives: `{value}{\" \"}`, or keep the text on the value's line.");
  process.exit(1);
}
console.log(`PASS  ${texts} JSX text nodes: none loses its space at a line break`);
