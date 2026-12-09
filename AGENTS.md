# YuanPang Blog

This repository is the source for YuanPang Blog, a static site on GitHub Pages
for learning notes and essays on AI, software, and related topics. It uses
Jekyll with the YAT theme files in this repository. Base changes and pull
requests on `main`.

## Local setup and checks

Use Git, Ruby 3.3, Bundler 2.5.7, and a local compiler and build tools for native
gems. From the repository root, install Bundler for your Ruby if needed, then
install the dependencies pinned in `Gemfile.lock` (including Jekyll 4.3.3).

```sh
gem install bundler -v 2.5.7
bundle install
bundle exec jekyll build
```

Use a successful build as the local check. Jekyll writes the generated site to
`_site/`. Preview from the repository root with `bundle exec jekyll serve` and
open `http://localhost:4000`. Check the pages you changed, including links,
images, code blocks, and rendered math where applicable. Restart the server
after changing `_config.yml`. See the [README development section](README.md#development).

## Posts, drafts, and images

- Put publishable Markdown posts in `_posts/YYYY-MM-DD-slug.md`. Follow nearby
  posts for YAML front matter. Use `layout: post`, a `title`, and the applicable
  `categories` and `tags`. Match the filename date if you specify a `date`.
  Keep existing post filenames and URLs stable when editing.
- Keep work in progress in `_drafts/slug.md`. Its ignore rules keep new drafts
  local by default. Run `bundle exec jekyll serve --drafts` to preview them.
  The normal build skips `_drafts/`.
- Put post images under `assets/images/<topic-or-series>/` and shared banners
  in `assets/images/banners/`. Use descriptive alt text and Jekyll's
  `relative_url` filter for inline images, for example
  `![Description of the figure]({{ '/assets/images/complexity/p-np.svg' | relative_url }})`.
  Use a site-root path such as `/assets/images/banners/home.jpeg` in `banner`
  front matter.

## Publication

GitHub Pages publishes from the root of `main`. Get the repository owner's
explicit approval before merging to `main`, deploying, or publishing posts,
drafts, figures, or other site changes. This repository is public, and pushed
branches and pull requests expose their source files. Get the owner's explicit
approval before sharing unpublished material there. Keep secrets and private
material out of the repository. Leave generated output and local dependencies
out of commits.
