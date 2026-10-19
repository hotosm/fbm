import js from "@eslint/js";
import prettier from "eslint-config-prettier";
import { createTypeScriptImportResolver } from "eslint-import-resolver-typescript";
import importX from "eslint-plugin-import-x";
import jsxA11y from "eslint-plugin-jsx-a11y";
import reactHooks from "eslint-plugin-react-hooks";
import simpleImportSort from "eslint-plugin-simple-import-sort";
import globals from "globals";
import tseslint from "typescript-eslint";

// layers only import downwards: features -> (map, state) -> sources -> core, with ui as a leaf of shared components that anything above core may use
const layer = (from, forbidden) => ({
  files: [`src/${from}/**`],
  rules: {
    "no-restricted-imports": [
      "error",
      {
        patterns: forbidden.map((f) => ({ group: [`@/${f}`, `@/${f}/*`], message: `${from} must not depend on ${f}` })),
      },
    ],
  },
});

export default tseslint.config(
  { ignores: ["dist", "node_modules", "rust", "bench", "public"] },
  js.configs.recommended,
  tseslint.configs.strictTypeChecked,
  tseslint.configs.stylisticTypeChecked,
  {
    languageOptions: {
      globals: globals.browser,
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    settings: { "import-x/resolver-next": [createTypeScriptImportResolver()] }, // follows the @/ alias, so no-cycle sees real imports
    plugins: {
      "react-hooks": reactHooks,
      "jsx-a11y": jsxA11y,
      "import-x": importX,
      "simple-import-sort": simpleImportSort,
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      ...jsxA11y.flatConfigs.recommended.rules,
      "simple-import-sort/imports": "error",
      "simple-import-sort/exports": "error",
      "import-x/no-cycle": "error",
      "import-x/no-default-export": "error",
      "@typescript-eslint/consistent-type-imports": ["error", { fixStyle: "inline-type-imports" }],
      "@typescript-eslint/no-unnecessary-condition": "error",
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
      "no-console": ["warn", { allow: ["warn", "error"] }],
      eqeqeq: "error",
    },
  },
  layer("core", ["sources", "map", "state", "features", "ui"]),
  layer("sources", ["map", "state", "features", "ui"]),
  layer("map", ["features", "ui"]),
  layer("state", ["map", "features", "ui"]),
  layer("ui", ["sources", "map", "state", "features"]),
  { files: ["**/*.js"], extends: [tseslint.configs.disableTypeChecked] },
  { files: ["*.config.{js,ts}"], rules: { "import-x/no-default-export": "off" } },
  // tests may assert on data they have just checked, and the network ones report what they measured
  { files: ["**/*.test.ts"], rules: { "@typescript-eslint/no-non-null-assertion": "off", "no-console": "off" } },
  prettier,
);
