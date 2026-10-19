interface ImportMetaEnv {
  // base URL of the vector search service (http or https), e.g. https://search.example.org; empty or unset hides the search
  readonly VITE_VECTOR_SEARCH_URL?: string;
  // where the Inference mode finds model_<variant>.onnx (default <base>models/, which `vite dev` / `vite preview` serve from public/models/)
  readonly VITE_INFERENCE_MODELS?: string;
}
