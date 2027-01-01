import { themes as prismThemes } from "prism-react-renderer";
import type { Config } from "@docusaurus/types";
import type * as Preset from "@docusaurus/preset-classic";

const config: Config = {
  title: "lwsp",
  tagline: "Live Weight Space Programming: edit a live model's weights, then test it as a real agent",
  url: "https://dakshjain24.github.io",
  baseUrl: "/lwsp/",
  onBrokenLinks: "throw",
  markdown: {
    hooks: {
      onBrokenMarkdownLinks: "throw",
    },
  },
  i18n: { defaultLocale: "en", locales: ["en"] },

  presets: [
    [
      "classic",
      {
        docs: {
          routeBasePath: "/",
          sidebarPath: "./sidebars.ts",
        },
        blog: false,
        theme: {
          customCss: "./src/css/custom.css",
        },
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: {
      defaultMode: "dark",
      respectPrefersColorScheme: true,
    },
    navbar: {
      title: "lwsp",
      items: [
        { type: "docSidebar", sidebarId: "docs", position: "left", label: "Docs" },
        { to: "/sdk", label: "Python SDK", position: "left" },
        { to: "/configuration", label: "Configuration", position: "left" },
        { to: "/cli", label: "Commands", position: "left" },
        { href: "https://github.com/dakshjain24/lwsp", label: "GitHub", position: "right" },
      ],
    },
    footer: {
      style: "dark",
      copyright: `MIT License · lwsp`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ["bash", "python", "json"],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
