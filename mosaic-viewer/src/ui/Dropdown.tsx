import { Check, ChevronDown, type LucideIcon, Search } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";

export interface DropdownOption {
  readonly id: string;
  readonly label: string;
  readonly hint?: string;
}

interface DropdownProps {
  readonly icon: LucideIcon;
  readonly title: string; // what the dropdown picks, shown as its label and as the empty state
  readonly options: readonly DropdownOption[];
  readonly value: string | null;
  readonly onChange: (id: string) => void;
  // when set, an entry that clears the choice is listed first
  readonly noneLabel?: string;
  readonly onClear?: () => void;
  readonly width?: string;
  readonly disabled?: boolean;
}

const SEARCH_FROM = 8;

// a button that opens a list; searchable once the list is long enough to need it
export function Dropdown({
  icon: Icon,
  title,
  options,
  value,
  onChange,
  noneLabel,
  onClear,
  width = "w-72",
  disabled = false,
}: DropdownProps): React.JSX.Element {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const root = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const listId = useId();
  const current = options.find((o) => o.id === value);

  useEffect(() => {
    if (!open) return;
    search.current?.focus(); // opening a searchable list is a request to type in it
    const close = (e: Event): void => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? options.filter((o) => `${o.label} ${o.hint ?? ""}`.toLowerCase().includes(q)) : options;
  }, [options, query]);

  const pick = (fn: () => void): void => {
    fn();
    setOpen(false);
    setQuery("");
  };

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        onClick={() => {
          setOpen(!open);
        }}
        className="flex h-9 max-w-72 items-center gap-2 rounded-lg px-2.5 text-sm transition hover:bg-white/10 disabled:opacity-40 aria-expanded:bg-white/10"
      >
        <Icon size={15} className="shrink-0 text-muted" />
        <span className="flex min-w-0 flex-col items-start leading-tight">
          <span className="text-[10px] uppercase tracking-wider text-muted">{title}</span>
          <span className="max-w-52 truncate">{current?.label ?? noneLabel ?? `Select ${title.toLowerCase()}`}</span>
        </span>
        <ChevronDown size={14} className="shrink-0 text-muted" />
      </button>
      {open && (
        <div
          className={`absolute left-0 top-full z-30 mt-1 ${width} overflow-hidden rounded-xl border border-line bg-surface-solid shadow-2xl`}
        >
          {options.length >= SEARCH_FROM && (
            <label className="flex items-center gap-2 border-b border-line px-3 py-2 text-sm">
              <Search size={14} className="text-muted" />
              <input
                ref={search}
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                }}
                placeholder={`Search ${options.length} ${title.toLowerCase()}s`}
                className="w-full bg-transparent outline-none placeholder:text-muted"
              />
            </label>
          )}
          <ul id={listId} role="listbox" aria-label={title} className="max-h-[60vh] overflow-y-auto p-1 text-sm">
            {onClear && (
              <Option
                label={noneLabel ?? "None"}
                selected={value === null}
                onSelect={() => {
                  pick(onClear);
                }}
              />
            )}
            {shown.map((o) => (
              <Option
                key={o.id}
                label={o.label}
                hint={o.hint}
                selected={o.id === value}
                onSelect={() => {
                  pick(() => {
                    onChange(o.id);
                  });
                }}
              />
            ))}
            {shown.length === 0 && <li className="px-2 py-2 text-muted">Nothing matches</li>}
          </ul>
        </div>
      )}
    </div>
  );
}

function Option({
  label,
  hint,
  selected,
  onSelect,
}: {
  label: string;
  hint?: string | undefined;
  selected: boolean;
  onSelect: () => void;
}): React.JSX.Element {
  return (
    <li role="option" aria-selected={selected}>
      <button
        type="button"
        onClick={onSelect}
        className="flex w-full items-start gap-2 rounded-lg px-2 py-1.5 text-left hover:bg-white/10"
      >
        <Check size={14} className={`mt-0.5 shrink-0 ${selected ? "text-accent" : "invisible"}`} />
        <span className="min-w-0">
          <span className="block truncate">{label}</span>
          {hint && <span className="block truncate text-xs text-muted">{hint}</span>}
        </span>
      </button>
    </li>
  );
}
