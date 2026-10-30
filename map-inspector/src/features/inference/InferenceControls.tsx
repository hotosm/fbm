import { Cpu, Gauge, Grid3x3, MonitorCog } from "lucide-react";

import {
  cellMargin,
  type Decoder,
  DECODERS,
  type Encoder,
  ENCODERS,
  type Runtime,
  STRIDES,
  type Variant,
  VARIANTS,
} from "@/core/inference";
import { Segmented } from "@/ui/primitives";

import { ImageryPicker } from "./ImageryPicker";
import { useInference } from "./store";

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

// the options of the Inference mode, in the strip above the map: imagery, encoder (DINOv3 or distilled) and decoder (4.1w or 4.1w-fast), model file, runtime (and WASM threads), postprocessing (Rust
// or Python, regularised or not), the stride of the model's windows, and how many tiles may be in flight
export function InferenceControls(): React.JSX.Element {
  const config = useInference((s) => s.config);
  const limit = useInference((s) => s.limit);
  const available = useInference((s) => s.available);
  const sizes = useInference((s) => s.sizes);
  const webgpu = useInference((s) => s.webgpu);
  const { setConfig, setLimit } = useInference.getState();

  return (
    <>
      <ImageryPicker />
      <Segmented<Encoder>
        label="Encoder"
        value={config.encoder}
        onChange={(encoder) => {
          setConfig({ encoder });
        }}
        options={ENCODERS}
      />
      <Segmented<Decoder>
        label="Decoder"
        value={config.decoder}
        onChange={(decoder) => {
          setConfig({ decoder });
        }}
        options={DECODERS}
      />
      {available?.length === 0 && (
        <span className="text-xs text-red-400">no model files for this encoder + decoder</span>
      )}
      <Select<Variant>
        label="Model file"
        icon={Cpu}
        value={config.variant}
        options={VARIANTS.map((v) => ({
          id: v,
          label: `${v}${sizes[v] ? ` (${Math.round(sizes[v])} MB)` : ""}${available && !available.includes(v) ? " – missing" : ""}`,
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
      <label
        className="flex items-center gap-1.5 text-xs text-muted"
        title="Regular outlines as generate-predictions writes them (squared walls, round huts, no overlaps); off: the model's instances as pixel polygons"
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
        label="Stride: px between the model's 256 px windows; each keeps the buildings centred in its middle stride x stride px, so they have (256 - stride) / 2 px of context. 256 = whole tiles, no overlap; smaller costs (256 / stride)^2 times the model runs"
        icon={Grid3x3}
        value={config.stride}
        options={STRIDES.map((s) => ({
          id: s,
          label: s === 256 ? "stride 256 (tiles)" : `stride ${s} (+${cellMargin(s)} px)`,
        }))}
        onChange={(stride) => {
          setConfig({ stride });
        }}
      />
      <Select<number>
        label="Tiles in flight"
        icon={Gauge}
        value={limit}
        options={[1, 2, 3, 4, 5, 6, 8, 10, 12, 16].map((n) => ({ id: n, label: `${n} in flight` }))}
        onChange={setLimit}
      />
    </>
  );
}
