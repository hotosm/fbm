import { type LucideIcon } from "lucide-react";
import { type ButtonHTMLAttributes, type CSSProperties, type HTMLAttributes } from "react";

export function Panel({ className = "", children, ...rest }: HTMLAttributes<HTMLDivElement>): React.JSX.Element {
  return (
    <div className={`rounded-2xl border border-line bg-surface shadow-xl backdrop-blur-xl ${className}`} {...rest}>
      {children}
    </div>
  );
}

interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  readonly icon: LucideIcon;
  readonly label: string;
  readonly active?: boolean;
}

export function IconButton({
  icon: Icon,
  label,
  active = false,
  className = "",
  ...rest
}: IconButtonProps): React.JSX.Element {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      aria-pressed={active}
      className={`grid size-8 place-items-center rounded-lg text-muted transition hover:bg-white/10 hover:text-ink aria-pressed:bg-white/15 aria-pressed:text-ink ${className}`}
      {...rest}
    >
      <Icon size={16} />
    </button>
  );
}

interface SliderProps {
  readonly label: string;
  readonly value: number; // 0..1
  readonly onChange: (value: number) => void;
  readonly className?: string;
}

export function Slider({ label, value, onChange, className = "" }: SliderProps): React.JSX.Element {
  return (
    <input
      type="range"
      min={0}
      max={1}
      step={0.05}
      value={value}
      aria-label={label}
      onChange={(e) => {
        onChange(Number(e.target.value));
      }}
      // the filled part of the track is drawn from this variable, since a range input has no native fill
      style={{ "--fill": `${value * 100}%` } as CSSProperties}
      className={`slider block w-full ${className}`}
    />
  );
}

interface SegmentedProps<T extends string> {
  readonly label: string;
  readonly options: readonly {
    readonly id: T;
    readonly label: string;
    readonly icon?: LucideIcon;
    readonly disabled?: boolean;
  }[];
  readonly value: T;
  readonly onChange: (id: T) => void;
}

// a row of mutually exclusive choices that all stay visible
export function Segmented<T extends string>({ label, options, value, onChange }: SegmentedProps<T>): React.JSX.Element {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-lg bg-white/5 p-0.5">
      {options.map(({ id, label: text, icon: Icon, disabled = false }) => (
        <button
          key={id}
          type="button"
          role="radio"
          aria-checked={id === value}
          disabled={disabled}
          onClick={() => {
            onChange(id);
          }}
          className="flex h-8 items-center gap-1.5 rounded-md px-2.5 text-xs text-muted transition hover:text-ink disabled:opacity-40 aria-checked:bg-white/15 aria-checked:text-ink"
        >
          {Icon && <Icon size={14} />}
          {text}
        </button>
      ))}
    </div>
  );
}
