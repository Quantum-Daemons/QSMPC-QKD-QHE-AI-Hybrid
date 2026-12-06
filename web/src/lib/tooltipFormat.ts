/**
 * Tooltip formatters under recharts 3 (Round 86, batch 38; the owner's choice of 2026-12-06 to move off recharts 2,
 * which npm now marks deprecated).
 *
 * recharts 3 types a `<Tooltip formatter>`'s value as `ValueType | undefined` and its name as `NameType | undefined`,
 * and a `labelFormatter`'s label as a `ReactNode`; recharts 2 let each chart type them as it chose. Every chart here
 * formats numeric series on numeric or named axes, so these adapters read the value as a number and the name and label
 * as text, and pass an empty value through unformatted: recharts 2 never handed one to these formatters, so the text a
 * reader sees is unchanged.
 */
import type { ReactNode } from "react";
import type { DefaultTooltipContentProps } from "recharts";

type TooltipFormatter = NonNullable<DefaultTooltipContentProps["formatter"]>;
type TooltipLabelFormatter = NonNullable<DefaultTooltipContentProps["labelFormatter"]>;

/** A formatter of numbers, with the name as text and the entry as the chart's own row type. */
export function numberFormatter<E = unknown>(
  f: (value: number, name: string, entry: E, index: number) => ReactNode | [ReactNode, string],
): TooltipFormatter {
  return (value, name, entry, index) =>
    value === undefined || value === null ? null : f(Number(value), String(name ?? ""), entry as unknown as E, index);
}

/** A label formatter for a numeric axis. */
export function numberLabel(f: (label: number) => ReactNode): TooltipLabelFormatter {
  return (label) => f(Number(label));
}

/** A label formatter for a named axis. */
export function textLabel(f: (label: string) => ReactNode): TooltipLabelFormatter {
  return (label) => f(String(label ?? ""));
}
