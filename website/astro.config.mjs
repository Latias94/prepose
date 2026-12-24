import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://latias94.github.io',
  base: '/prepose',
  integrations: [
    starlight({
      title: 'prepose',
      logo: { src: './src/assets/prepose-mark.svg' },
      favicon: '/prepose-mark.svg',
      editLink: { baseUrl: 'https://github.com/Latias94/prepose/edit/main/website/' },
      expressiveCode: { themes: ['github-dark-default', 'github-light-default'] },
      customCss: ['./src/styles/custom.css'],
      components: {
        Hero: './src/components/Hero.astro',
        SocialIcons: './src/components/SocialIcons.astro',
        ThemeProvider: './src/components/ThemeProvider.astro',
      },
      sidebar: [
        {
          label: 'Getting started',
          items: [
            'getting-started/installation',
            'getting-started/quickstart',
            'getting-started/feature-flags',
          ],
        },
        {
          label: 'Concepts',
          items: [
            'concepts',
            'concepts/pclip-wire-format',
            'concepts/determinism-and-simd',
            'concepts/aosoa8-and-zero-alloc',
            'concepts/scale-inheritance-and-dqs',
          ],
        },
        {
          label: 'Guides',
          items: [
            'guides',
            'guides/cooking-and-precision',
            'guides/blending-and-bindings',
            'guides/root-motion-and-scalars',
            'guides/streaming-database',
            'guides/webgpu-compute',
            'guides/afterpose-integration',
          ],
        },
        {
          label: 'Benchmarks & scope',
          items: ['benchmarks/benchmarks', 'benchmarks/cpp-shootout', 'benchmarks/non-goals'],
        },
        {
          label: 'Reference',
          items: ['reference/sandbox', 'reference/crates-and-msrv', 'reference/contributing'],
        },
      ],
    }),
  ],
});
