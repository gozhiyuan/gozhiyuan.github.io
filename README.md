# Pango’s Blog

Learning notes and essays by Pango on building machine learning systems
end to end: model architecture and training, kernels, serving, agents, and
robotics and world models.

- Site: <https://gozhiyuan.github.io/>
- About, with the skills map, series, and course notes: <https://gozhiyuan.github.io/about.html>
- RSS feed: <https://gozhiyuan.github.io/feed.xml>
- LinkedIn: <https://www.linkedin.com/in/zhiyuan-leon-liu-120262116>

The [About page](https://gozhiyuan.github.io/about.html) is the current index.
It counts posts and series parts when the site is built, so check there for
the latest posts.

## Skills map

Six areas, each backed by published posts. The
[skills map](https://gozhiyuan.github.io/about.html#skills) lists more.

| Area | Start with |
| --- | --- |
| [Model architecture](https://gozhiyuan.github.io/about.html#modeling) | [DeepSeek’s MLA and MoE layers in PyTorch](https://gozhiyuan.github.io/large-language-model/2025/03/01/deepseek-base-model.html#pytorch-example-of-moe-and-mla) · [LLM architectures and hyperparameters](https://gozhiyuan.github.io/large-language-model/2025/08/02/stanford-llm-03.html) |
| [Training LLMs from scratch](https://gozhiyuan.github.io/about.html#training) | [Data, tensor, and pipeline parallelism](https://gozhiyuan.github.io/large-language-model/distributed-training/2025/09/06/stanford-llm-07.html) · [A worked example of the GRPO training loop](https://gozhiyuan.github.io/large-language-model/reinforcement-learning/2025/10/20/stanford-llm-17.html) |
| [Implementation and kernels](https://gozhiyuan.github.io/about.html#implementation) | [A weighted-sum kernel in Triton](https://gozhiyuan.github.io/large-language-model/gpu-acceleration/2025/09/10/triton-introduction.html) · [A CUDA kernel, line by line](https://gozhiyuan.github.io/deep-learning-systems/gpu-acceleration/2022/10/30/cmu-dlsys-12.html#gpu-cuda-implementation) |
| [LLM serving and infrastructure](https://gozhiyuan.github.io/about.html#serving) | [Block tables and the KV cache in nano-vLLM](https://gozhiyuan.github.io/large-language-model/llm-inference/2026/09/09/nanovllm-02.html) · [Radix-tree prefix reuse in Mini-SGLang](https://gozhiyuan.github.io/large-language-model/llm-inference/2026/09/25/minisglang-03.html) |
| [Agent development](https://gozhiyuan.github.io/about.html#agents) | [Tools and protocols for agent harnesses](https://gozhiyuan.github.io/large-language-model/agents/harness-engineering/2026/05/23/harness-engineering-02.html) · [LLM agents, from ReAct to long-term memory](https://gozhiyuan.github.io/llm-agents/2024/11/01/ucb-llm-agent-02.html) |
| [Robotics and world models](https://gozhiyuan.github.io/about.html#robotics) | [π0’s flow-matching VLA architecture, in code](https://gozhiyuan.github.io/robotics/vla/flow-matching/2026/05/10/pi0-series-1.html) · [From imitation learning to world action models](https://gozhiyuan.github.io/robotics/vla/world-models/2026/05/06/robot-learning-evolution.html) |

## Deep-dive series

Multi-part walkthroughs. Each link opens part 1; the
[series section](https://gozhiyuan.github.io/about.html#series) shows the
current part counts.

- [DeepSeek, paper by paper](https://gozhiyuan.github.io/large-language-model/2025/03/01/deepseek-base-model.html):
  base models through V3, then reasoning models through GRPO and R1.
- [nano-vLLM, read step by step](https://gozhiyuan.github.io/large-language-model/llm-inference/2026/09/06/nanovllm-01.html):
  the scheduler, KV-cache blocks, the forward pass, and tensor parallelism in a
  small offline engine.
- [Mini-SGLang, one request’s journey](https://gozhiyuan.github.io/large-language-model/llm-inference/2026/09/12/minisglang-01.html):
  from an HTTP request through scheduling, cache management, attention, and
  CUDA graph replay.
- [Agent harness engineering](https://gozhiyuan.github.io/large-language-model/agents/harness-engineering/2026/05/23/harness-engineering-01.html):
  sandboxes, agent lifecycles, multi-agent orchestration, memory, and feedback
  for long-running agents.

## Course notes

Lecture-by-lecture notes from university and open courses, including Stanford
CS336 (language modeling from scratch), MIT TinyML and efficient deep learning,
CMU deep learning systems, UC Berkeley deep reinforcement learning and LLM
agents, robot learning and manipulation, distributed systems, and industrial
recommender systems. The
[course notes section](https://gozhiyuan.github.io/about.html#course-notes)
lists each course with takeaways and links to every lecture.

## Development

The site is built with [Jekyll](https://jekyllrb.com/) 4.3 and published by
GitHub Pages from the root of `main`. Use Ruby 3.3 and Bundler 2.5.7, plus a
local compiler and build tools for native gems:

```sh
gem install bundler -v 2.5.7
bundle install
bundle exec jekyll build        # writes the site to _site/
bundle exec jekyll serve        # preview at http://localhost:4000
bundle exec jekyll serve --drafts   # include _drafts/ in the preview
```

GitHub Pages builds the live site with its own pinned Jekyll 3.10 in safe mode,
not the Jekyll 4.3 in `Gemfile.lock`. Avoid Liquid filters added in Jekyll 4,
such as `find`, which render empty on the live site without failing the build.

Restart the server after changing `_config.yml`. Without a local Ruby, the same
build runs in Docker:

```sh
docker run --rm -v "$PWD":/srv -w /srv ruby:3.3 \
  bash -c 'gem install bundler -v 2.5.7 && bundle install && bundle exec jekyll build'
```

Where things live:

- `_posts/YYYY-MM-DD-slug.md`: published posts. `_drafts/`: work in progress.
- `assets/images/<topic-or-series>/`: post images. `assets/images/banners/`:
  banners.
- `about.html`: the About page. Its course notes come from
  `_data/about_courses.yml` and its series cards from `_data/about_series.yml`.

See [AGENTS.md](AGENTS.md) for writing conventions and the checklist required
for every post change.

## Credits and license

The layout is based on the [YAT theme](https://github.com/jeffreytse/jekyll-theme-yat)
by Jeffrey Tse, under the MIT license in [LICENSE.txt](LICENSE.txt).
