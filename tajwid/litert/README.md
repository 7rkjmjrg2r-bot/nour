# LiteRT.js (runtime WebAssembly)

`litert_wasm_internal.*` et `litert_wasm_compat_internal.*` sont copiés sans modification du paquet
[`@litertjs/core@2.6.0`](https://www.npmjs.com/package/@litertjs/core) (dossier `wasm/`), et
`../litert-core.js` est ce même paquet (avec `@litertjs/wasm-utils`) regroupé en un seul fichier par esbuild.
Google LLC, licence Apache 2.0 (texte dans `LICENSE`). Seules les versions sans fils d'exécution sont
incluses : elles fonctionnent sans en-têtes d'isolation, y compris sur iPhone.
