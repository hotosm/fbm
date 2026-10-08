import { Pause, Play } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";

import { DIFF_RGB } from "@/core/diff";
import { type ProjectMap } from "@/features/project/useProjectMap";
import { MapView, type MapViewProps } from "@/map/MapView";
import { registerDataset } from "@/map/useRegisterSources";
import { useCompare } from "@/state/compare";
import { DATASETS, getDataset } from "@/state/datasets";
import { useSession } from "@/state/session";
import { Panel, Segmented } from "@/ui/primitives";

import { CompareBar } from "./CompareBar";
import { commonChannels, compareLayers, resolveSides, type Sides } from "./layers";
import { SwipeHandle } from "./SwipeHandle";

const BLINK_MS = 900;
const rgb = (c: readonly number[]): string => `rgb(${c.join(",")})`;

function SideTag({
  letter,
  name,
  className = "",
}: {
  letter: "A" | "B";
  name: string;
  className?: string;
}): React.JSX.Element {
  return (
    <Panel
      className={`pointer-events-none absolute top-3 z-10 flex items-center gap-2 px-2.5 py-1.5 text-xs ${className}`}
    >
      <span
        className="grid size-5 place-items-center rounded-full text-[11px] font-semibold text-black"
        style={{ background: rgb(letter === "A" ? DIFF_RGB.onlyA : DIFF_RGB.onlyB) }}
      >
        {letter}
      </span>
      {name}
    </Panel>
  );
}

// two ways of looking at the same place with different data: compare models, or datasets, on one project and one camera
export function CompareView({ pm }: { pm: ProjectMap }): React.JSX.Element {
  const predictionList = useSession((s) => s.predictionList);
  const datasetId = useSession((s) => s.datasetId);
  const projectId = useSession((s) => s.projectId);
  const camera = useSession((s) => s.camera);
  const setCamera = useSession((s) => s.setCamera);
  const config = useCompare();
  const {
    subject,
    mode,
    channel: wanted,
    base,
    opacity,
    groundTruth,
    models,
    datasets,
    swipe,
    blinkShowsB,
    blinkPlaying,
  } = config;
  const { setSwipe, setBlink } = config;

  const sides = useMemo(
    () =>
      resolveSides({ subject, mode, channel: wanted, base, opacity, groundTruth, models, datasets }, predictionList),
    [subject, mode, wanted, base, opacity, groundTruth, models, datasets, predictionList],
  );
  const channels = useMemo(
    () => (sides && subject === "models" ? commonChannels(sides, predictionList) : []),
    [sides, subject, predictionList],
  );
  // the chosen channel if both models have it, otherwise the first one they share
  const channel = channels.includes(wanted) ? wanted : (channels[0] ?? wanted);

  // layers that name a dataset need its sources registered before the maps ask for tiles
  const needed = subject === "datasets" ? `${sides?.a ?? ""},${sides?.b ?? ""}` : datasetId;
  useLayoutEffect(() => {
    for (const id of needed.split(",")) {
      const d = id ? getDataset(id) : undefined;
      if (d) registerDataset(d);
    }
  }, [needed]);

  const layers = useMemo(
    () =>
      sides
        ? compareLayers(
            { subject, mode, channel, base, opacity, groundTruth, models, datasets },
            sides,
            channel,
            datasetId,
          )
        : null,
    [sides, subject, mode, channel, base, opacity, groundTruth, models, datasets, datasetId],
  );

  useEffect(() => {
    if (mode !== "blink" || !blinkPlaying) return;
    const timer = setInterval(() => {
      setBlink({ showsB: !useCompare.getState().blinkShowsB });
    }, BLINK_MS);
    return () => {
      clearInterval(timer);
    };
  }, [mode, blinkPlaying, setBlink]);

  const mapProps: Omit<MapViewProps, "layers"> = {
    projectId,
    oamUrl: pm.oamUrl,
    footprint: pm.footprint,
    camera,
    onCamera: setCamera,
    onClick: () => undefined,
  };
  const name = (id: string): string =>
    (subject === "models"
      ? predictionList.find((m) => m.id === id)?.label
      : DATASETS.find((d) => d.id === id)?.label) ?? id;

  const stage = useRef<HTMLDivElement>(null);

  return (
    <>
      <CompareBar sides={sides} models={predictionList} channels={channels} />
      <main ref={stage} className="relative min-h-0 flex-1 overflow-hidden bg-black">
        {!sides || !layers ? (
          <p className="grid h-full place-items-center text-sm text-muted">
            Open a folder with at least one model to compare models.
          </p>
        ) : (
          <Stage
            mode={mode}
            sides={sides}
            layers={layers}
            mapProps={mapProps}
            name={name}
            swipe={swipe}
            onSwipe={setSwipe}
            stage={stage}
            blinkShowsB={blinkShowsB}
            blinkPlaying={blinkPlaying}
            onBlink={setBlink}
          />
        )}
      </main>
    </>
  );
}

interface StageProps {
  readonly mode: ReturnType<typeof useCompare.getState>["mode"];
  readonly sides: Sides;
  readonly layers: NonNullable<ReturnType<typeof compareLayers>>;
  readonly mapProps: Omit<MapViewProps, "layers">;
  readonly name: (id: string) => string;
  readonly swipe: number;
  readonly onSwipe: (v: number) => void;
  readonly stage: React.RefObject<HTMLElement | null>;
  readonly blinkShowsB: boolean;
  readonly blinkPlaying: boolean;
  readonly onBlink: (patch: { showsB?: boolean; playing?: boolean }) => void;
}

function Stage({
  mode,
  sides,
  layers,
  mapProps,
  name,
  swipe,
  onSwipe,
  stage,
  blinkShowsB,
  blinkPlaying,
  onBlink,
}: StageProps): React.JSX.Element {
  switch (mode) {
    case "side":
      return (
        <div className="grid h-full grid-cols-2 gap-px bg-black">
          <section className="relative min-w-0">
            <MapView {...mapProps} layers={layers.a} />
            <SideTag letter="A" name={name(sides.a)} className="left-3" />
          </section>
          <section className="relative min-w-0">
            <MapView {...mapProps} layers={layers.b} />
            <SideTag letter="B" name={name(sides.b)} className="left-3" />
          </section>
        </div>
      );
    case "swipe":
      return (
        <div className="absolute inset-0">
          <MapView {...mapProps} layers={layers.a} />
          {/* B sits over A and is clipped to the right of the divider, so the two maps share every pixel of the screen */}
          <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${swipe * 100}%)` }}>
            <MapView {...mapProps} layers={layers.b} />
          </div>
          <SwipeHandle value={swipe} onChange={onSwipe} container={stage} />
          <SideTag letter="A" name={name(sides.a)} className="left-3" />
          <SideTag letter="B" name={name(sides.b)} className="right-3" />
        </div>
      );
    case "blink":
      return (
        <div className="absolute inset-0">
          <MapView {...mapProps} layers={layers.blink(blinkShowsB)} />
          <SideTag letter={blinkShowsB ? "B" : "A"} name={name(blinkShowsB ? sides.b : sides.a)} className="left-3" />
          <Panel className="absolute bottom-10 left-1/2 z-10 flex -translate-x-1/2 items-center gap-2 p-1.5">
            <Segmented
              label="Showing"
              value={blinkShowsB ? "b" : "a"}
              onChange={(id) => {
                onBlink({ showsB: id === "b", playing: false });
              }}
              options={[
                { id: "a", label: `A · ${name(sides.a)}` },
                { id: "b", label: `B · ${name(sides.b)}` },
              ]}
            />
            <button
              type="button"
              aria-label={blinkPlaying ? "Pause blinking" : "Blink automatically"}
              onClick={() => {
                onBlink({ playing: !blinkPlaying });
              }}
              className="grid size-8 place-items-center rounded-lg text-muted hover:bg-white/10 hover:text-ink"
            >
              {blinkPlaying ? <Pause size={16} /> : <Play size={16} />}
            </button>
          </Panel>
        </div>
      );
    case "diff":
      return (
        <div className="absolute inset-0">
          <MapView {...mapProps} layers={layers.diff} />
          <Panel className="absolute bottom-10 left-3 z-10 flex items-center gap-4 px-3 py-2 text-xs">
            {[
              { rgb: DIFF_RGB.onlyA, text: `Only A · ${name(sides.a)}` },
              { rgb: DIFF_RGB.onlyB, text: `Only B · ${name(sides.b)}` },
              { rgb: DIFF_RGB.both, text: "Both" },
            ].map(({ rgb: c, text }) => (
              <span key={text} className="flex items-center gap-1.5">
                <span className="size-3 rounded-sm" style={{ background: rgb(c) }} />
                {text}
              </span>
            ))}
          </Panel>
        </div>
      );
  }
}
