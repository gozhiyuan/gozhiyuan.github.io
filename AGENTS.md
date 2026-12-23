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

## When you add a post

Most of the About page updates itself when the site builds:

- The post, lecture-note, and course-offering counters.
- Series part counts and part-1 links. A post joins a series when its filename
  contains the series' `match` text in `_data/about_series.yml`, for example
  `_posts/2026-12-01-nanovllm-05.md` for nano-vLLM. Name new parts that way.
- Course lecture lists, once the lecture is added to `_data/about_courses.yml`
  (title, post filename without `.md`, takeaway).

Update the About page by hand only for editorial changes:

- **New series**: add an entry to `_data/about_series.yml` (`match`, `path`,
  `title`, `text`), and revise the series intro in `about.html` if it no longer
  describes the set.
- **Stronger evidence for a skill area**: swap a link in that area's card in the
  skills map in `about.html`. Keep two or three links per card and link with
  `{% post_url ... %}`, so a mistyped filename fails the build.
- **New skill area**: add a card with its own `id` to the skills map in
  `about.html`, and update the "Six areas" intro.

Touch `README.md` only for a new series or a new skill area. It cannot run
Liquid on GitHub, so it links to the About page and part 1 of each series
rather than listing posts. Its links must be live URLs on
`https://gozhiyuan.github.io`: check each one against the built `_site/`.

In the About page, README, and other public text, refer to the author only as
YuanPang (the `gozhiyuan` handle inside URLs is fine), and mention only work
that is published on the site.

After any of these edits, build the site and check the About page headings,
cards, and counts.

## Publication

GitHub Pages publishes from the root of `main`. Get the repository owner's
explicit approval before merging to `main`, deploying, or publishing posts,
drafts, figures, or other site changes. This repository is public, and pushed
branches and pull requests expose their source files. Get the owner's explicit
approval before sharing unpublished material there. Keep secrets and private
material out of the repository. Leave generated output and local dependencies
out of commits.
