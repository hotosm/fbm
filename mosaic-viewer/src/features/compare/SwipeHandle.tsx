import { ChevronsLeftRight } from "lucide-react";
import { type RefObject, useRef } from "react";

interface Props {
  readonly value: number; // 0..1 from the left edge
  readonly onChange: (value: number) => void;
  readonly container: RefObject<HTMLElement | null>;
}

const STEP = 0.02;
const clamp = (v: number): number => Math.min(0.98, Math.max(0.02, v));

// the divider of the swipe view: drag it, or focus it and use the arrow keys
export function SwipeHandle({ value, onChange, container }: Props): React.JSX.Element {
  const dragging = useRef(false);
  const move = (clientX: number): void => {
    const rect = container.current?.getBoundingClientRect();
    if (rect) onChange(clamp((clientX - rect.left) / rect.width));
  };
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label="Swipe position"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}
      style={{ left: `${value * 100}%` }}
      className="absolute inset-y-0 z-20 w-8 -translate-x-1/2 cursor-ew-resize touch-none outline-none"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        dragging.current = true;
      }}
      onPointerMove={(e) => {
        if (dragging.current) move(e.clientX);
      }}
      onPointerUp={() => {
        dragging.current = false;
      }}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft") onChange(clamp(value - STEP));
        if (e.key === "ArrowRight") onChange(clamp(value + STEP));
      }}
    >
      <div className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_6px_rgba(0,0,0,0.6)]" />
      <div className="absolute left-1/2 top-1/2 grid size-9 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border border-line bg-surface-solid text-ink shadow-xl">
        <ChevronsLeftRight size={16} />
      </div>
    </div>
  );
}
