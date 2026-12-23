# Leon Pango’s Blog

This repository is the source for Leon Pango’s Blog, a static site on GitHub Pages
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
- Before a post change is done, complete the
  [post change checklist](#post-change-checklist).

## Post change checklist

**Required for every post change**: a new post, a new part of a series, or a
substantial revision of a post. Complete every item before you consider the
change done or open a pull request, and say in the pull request that you did.

- [ ] **Series filename.** A post in a series has a filename containing that
  series' `match` text from `_data/about_series.yml`, for example
  `_posts/2026-12-01-nanovllm-05.md` for nano-vLLM. That is how the About page
  counts its parts. For a new series, add an entry there (`match`, `path`,
  `title`, `text`) and revise the series intro in `about.html` if it no longer
  describes the set.
- [ ] **Skills map.** Decide whether the post is stronger evidence for a skill
  area than a link in that area's card, or opens a new area. If so, update the
  skills map in `about.html`: keep two or three links per card, link with
  `{% post_url ... %}` so a mistyped filename fails the build, and give a new
  area's card its own `id` and update the "Six areas" intro.
- [ ] **README.** Update `README.md` for a new series or a new skill area, and
  only then. It cannot run Liquid on GitHub, so it links to the About page and
  part 1 of each series rather than listing posts. Its links must be live URLs
  on `https://gozhiyuan.github.io`: check each one against the built `_site/`.
- [ ] **Rebuild and check About.** Build the site and open `_site/about.html`:
  confirm the headings, cards, post and series counts, and that every link has
  a target (no `href=""`). If the post belongs to a course, add its lecture to
  `_data/about_courses.yml` (title, post filename without `.md`, takeaway).
- [ ] **Names and scope.** In the post, About page, README, and other public
  text, refer to the author as Leon Pango, or Pango for short. Never write
  the surname Liu or the name Zhiyuan (the `gozhiyuan` handle inside URLs
  is fine), and mention only work that is published on the site. The
  former name YuanPang stays only where it is deliberate: the
  `author_alternate_names` structured data, the one "former name" line on the
  About page, and the existing Unsplash and Pexels profile links.

These update themselves when the site builds and need no edit: the post,
lecture-note, and course-offering counters, and each series card's part count
and part-1 link.

## Publication

GitHub Pages publishes from the root of `main`. A pull request that adds or
substantially revises a post must have the
[post change checklist](#post-change-checklist) completed first. Get the
repository owner's explicit approval before merging to `main`, deploying, or
publishing posts, drafts, figures, or other site changes. This repository is
public, and pushed branches and pull requests expose their source files. Get
the owner's explicit approval before sharing unpublished material there. Keep
secrets and private material out of the repository. Leave generated output and
local dependencies out of commits.
