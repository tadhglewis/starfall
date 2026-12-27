This is a modified fork of [Starfall](https://github.com/e01-ai/starfall) by e01.ai / Mike Luan, MIT licensed (see [LICENSE](LICENSE)).

Changes:

- `package-lock.json` downloads packages from registry.npmjs.org instead of a mirror.
- The Rajdhani and JetBrains Mono fonts are bundled from `@fontsource` instead of loaded from Google Fonts. Licence texts, along with the three.js one, are in `public/licenses/`.
- Removed the canonical, `og:url` and sitemap entries that point to the original site, and made the share image link relative.
- The build copies `LICENSE` and this file into `dist/`.
