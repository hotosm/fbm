import { Cpu, Gauge, MonitorCog } from "lucide-react";

import { POST_MODES, type PostMode, type Runtime, type Variant, VARIANTS } from "@/core/inference";
import { Segmented } from "@/ui/primitives";

import { ImageryPicker } from "./ImageryPicker";
import { useInference } from "./store";

const SIZES: Record<Variant, string> = { fp32: "98 MB", fp16: "49 MB", int8: "35 MB", int8conv: "25 MB" };
const MAX_THREADS = Math.max(1, (globalThis.navigator as Navigator | undefined)?.hardwareConcurrency ?? 4);

function Select<T extends string | number>({
  label,
  icon: Icon,
  value,
  options,
  onChange,
}: {
  label: string;
  icon: typeof Cpu;
  value: T;
  options: readonly { id: T; label: string; disabled?: boolean; title?: string }[];
  onChange: (v: T) => void;
}): React.JSX.Element {
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted" title={label}>
      <Icon size={14} />
      <select
        aria-label={label}
        value={String(value)}
        onChange={(e) => {
          const o = options.find((x) => String(x.id) === e.target.value);
          if (o) onChange(o.id);
        }}
        className="h-8 rounded-md bg-white/5 px-2 text-xs text-ink outline-none hover:bg-white/10"
      >
        {options.map((o) => (
          <option key={String(o.id)} value={String(o.id)} disabled={o.disabled ?? false} title={o.title}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

// the options of the Inference mode, in the strip above the map: imagery, model file, runtime (and WASM threads), postprocessing (Rust
// or Python, regularised or not), and how many tiles may be in flight
export function InferenceControls(): React.JSX.Element {
  const config = useInference((s) => s.config);
  const limit = useInference((s) => s.limit);
  const available = useInference((s) => s.available);
  const webgpu = useInference((s) => s.webgpu);
  const { setConfig, setLimit } = useInference.getState();

  return (
    <>
      <ImageryPicker />
      <Select<Variant>
        label="Model file"
        icon={Cpu}
        value={config.variant}
        options={VARIANTS.map((v) => ({
          id: v,
          label: `${v} (${SIZES[v]})${available && !available.includes(v) ? " – missing" : ""}`,
          disabled: available !== null && !available.includes(v),
        }))}
        onChange={(variant) => {
          setConfig({ variant });
        }}
      />
      <Segmented<Runtime>
        label="Runtime"
        value={config.runtime}
        onChange={(runtime) => {
          setConfig({ runtime });
        }}
        options={[
          { id: "webgpu", label: webgpu === false ? "WebGPU (unavailable)" : "WebGPU", disabled: webgpu === false },
          { id: "wasm", label: "WASM" },
        ]}
      />
      {config.runtime === "wasm" && (
        <Select<number>
          label={`WASM threads${crossOriginIsolated ? "" : " (page not cross-origin isolated: 1 thread only)"}`}
          icon={MonitorCog}
          value={config.threads}
          options={Array.from({ length: MAX_THREADS }, (_, i) => ({ id: i + 1, label: `${i + 1} thr` }))}
          onChange={(threads) => {
            setConfig({ threads });
          }}
        />
      )}
      <Segmented<PostMode>
        label="Postprocessing"
        value={config.post}
        onChange={(post) => {
          setConfig({ post });
        }}
        options={POST_MODES.map((p) => ({ id: p.id, label: p.label }))}
      />
      <label
        className="flex items-center gap-1.5 text-xs text-muted"
        title="Regular outlines as make-predictions writes them (squared walls, round huts, no overlaps); off: the model's instances as pixel polygons"
      >
        <input
          type="checkbox"
          checked={config.regularise}
          onChange={(e) => {
            setConfig({ regularise: e.target.checked });
          }}
        />
        Regularise
      </label>
      <Select<number>
        label="Tiles in flight"
        icon={Gauge}
        value={limit}
        options={[1, 2, 3, 4, 5].map((n) => ({ id: n, label: `${n} in flight` }))}
        onChange={setLimit}
      />
    </>
  );
}
