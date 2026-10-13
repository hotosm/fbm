import { type LucideIcon } from "lucide-react";
import { type ButtonHTMLAttributes } from "react";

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
      className={`grid size-8 place-items-center rounded-lg text-muted transition hover:bg-white/10 hover:text-ink disabled:opacity-30 disabled:hover:bg-transparent aria-pressed:bg-white/15 aria-pressed:text-ink ${className}`}
      {...rest}
    >
      <Icon size={16} />
    </button>
  );
}
