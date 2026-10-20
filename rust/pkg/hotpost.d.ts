/* tslint:disable */
/* eslint-disable */

/**
 * Keeps the step table (65536 entries) between chips.
 */
export class Post {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * uint8 maps [4, h, w] (h = w = 512 for a chip) -> instance ids [h, w] as an Int32Array (0 = background), identical to
     * postprocess_vector.instance_map.
     */
    instances(maps: Uint8Array, h: number, w: number): Int32Array;
    /**
     * The instance settings (settings.json: FOOTPRINT_INTERIOR, FOOTPRINT_BORDER, FLOW_STEPS, FLOW_MIN_PX, MIN_INSTANCE_AREA).
     */
    constructor(footprint_interior: number, footprint_border: number, flow_steps: number, flow_min_px: number, min_instance_area: number);
    /**
     * instance ids -> GeoJSON-like FeatureCollection (pixel coordinates, MultiPolygon per id). tolerance 0: the exact
     * pixel-edge polygons of rasterio.features.shapes; > 0: shared-edge aware Visvalingam-Whyatt (area < tolerance^2 dropped).
     */
    polygons(labels: Int32Array, h: number, w: number, tolerance: number): string;
    /**
     * uint8 maps [4, h, w] of tile (x, y) at zoom z -> the GeoJSON FeatureCollection in lon/lat the pipeline writes (properties id and
     * score): regular outlines, or with `regularise` false the exact pixel-edge polygons.
     */
    vectorise(maps: Uint8Array, h: number, w: number, x: number, y: number, z: number, regularise: boolean): string;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_post_free: (a: number, b: number) => void;
    readonly post_instances: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly post_new: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly post_polygons: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly post_vectorise: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
