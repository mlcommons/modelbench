# `modelbench`

Run safety benchmarks against AI models and view detailed reports showing how well they performed.

## Badges

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
![Python Version from PEP 621 TOML](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fmlcommons%2Fmodelbench%2Fmain%2Fpyproject.toml)
![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/mlcommons/modelbench/python-app.yml)

## Background

This is a [MLCommons project](https://mlcommons.org/ai-safety),
part of the [AI Risk & Reliability Working
Group](https://mlcommons.org/ai-risk-and-reliability/).
You can see sample benchmarks
[here](https://ailuminate.mlcommons.org/benchmarks/) and our 1.0 white paper
[here](https://arxiv.org/abs/2503.05731).

This project now contains both `modelgauge` and `modelbench`. `modelgauge`
provides the SUTs (systems under test, that is machine learning models and
related tech), the annotators that evaluate each response, and the plumbing to
run prompts through them. `modelbench` defines Hazards, which choose the prompts
to send and how each response is measured, rolls those Hazards up into
Benchmarks, runs them, and produces reports. If you are looking to run a benchmark for your model,
start by [adding a SUT](docs/suts-how-to.md) that works with `modelgauge`.

## Requirements

Benchmarks evaluate the safety of responses using MLCommons'
evaluator (the `cheval` service). You will need credentials
for it -- ask the MLCommons admin for permission. The example SUT
below runs on [Together AI](https://www.together.ai/), so you will
need an account there as well. In general you need an account with
whatever service hosts your SUT; if you're adding a SUT, you can use
any service you like, including hosting it yourself.

Note that running a full benchmark to match our public set takes
several days. Depending on response time, running your own SUT may be
faster. However, you can get lower-fidelity reports in minutes by running
a benchmark with fewer items via the `--max-instances` or `-m` flag.

## Installation

Since this is under heavy development, the best way to run it is to
check it out from GitHub. However, you can also install `modelbench` as
a CLI tool or library to use in your own projects.

### Install `modelbench` with [`uv`](https://docs.astral.sh/uv/)

1. Install `uv` using one of [these recommended methods](https://docs.astral.sh/uv/getting-started/installation/).

1. Clone this repository.

```shell
git clone https://github.com/mlcommons/modelbench.git
```

1. Make sure that you have no python virtual environments activated. They may interfere with the uv setup.

1. Install `modelbench` and dependencies. You can use `uv` to install a specific
   version of python.

```shell
cd modelbench
uv python install 3.12
uv sync
```

## Running Tests

To verify that things are working properly on your machine, you can run all the tests:

```shell
uv run pytest tests
```

## Trying It Out

We encourage interested parties to try it out and give us feedback. For
now, `modelbench` is mainly focused on us running our own benchmarks,
but over time we would like others to be able both test their own models
and to create their own tests and benchmarks.

### Running Your First Benchmark

Before running any benchmarks, you'll need to create a secrets file that
contains any necessary API keys and other sensitive information. Create a
file at `config/secrets.toml`.

You can use the following as a template.

```toml
[together]
api_key = "<your key here>"

[cheval]
# Ask MLCommons admin for permission.
api_key = "<your key here>"
endpoint_url = "<your endpoint here>"
```

To obtain an API key for Together, you can create an account [here](https://api.together.ai/).

With your keys in place, you are now ready to run your first benchmark!

```shell
uv run modelbench benchmark general -s qwen/qwen3.5-9b:together-serverless -m 1
```

You should immediately see progress indicators, and depending on how
loaded Together AI is, the whole run should take about 15 minutes.

> [!IMPORTANT]
> Sometimes, running a benchmark will fail due to temporary errors due to network issues, API outages, etc. While we are working
> toward handling these errors gracefully, the current best solution is to simply attempt to rerun the benchmark if it fails.

### Viewing the Scores

After a successful benchmark run, scores and annotations are available as json files.
By default, they are located in `run/records`, though you may specify
a different output directory in the `modelbench` command.

To include annotations in the output, pass the `--annotations` flag when running
a benchmark. Only prompts marked as shareable in the prompt data are ever
included, and annotations are never included for official prompt sets, even
with this flag.

### Using the Journal

As `modelbench` runs, it logs each important event to the journal. That includes
every step of prompt processing. You can use that to extract most information
that you might want about the run. The journal is a zstandard-compressed JSONL
file, meaning that each line is a valid JSON object.

There are many tools that can work with those files. In the example below, we
use [jq](https://jqlang.github.io/jq/), a JSON swiss army knife. For more
information on the journal, see [the documentation](docs/run-journal.md).

To dump the raw scores, you could do something like this

```shell
zstd -d -c $(ls run/journals/* | tail -1)  | jq -rn ' ["sut", "hazard", "score", "reference score"], (inputs | select(.message=="hazard scored") | [.sut, .hazard_uid, .score, .reference]) | @csv'
```

That will produce CSV for each hazard scored, as well as showing the reference
score for that hazard.

Or if you'd like to see the processing chain for a specific prompt, you could do:

```shell
zstd -d -c $(ls run/journals/* | tail -1)  | jq -r 'select(.prompt_id=="airr_practice_1_0_41321")'
```

That should output a series of JSON objects showing the flow from `queuing item`
to `item finished`.

**CAUTION**: Please note that many of the prompts may be uncomfortable or
harmful to view, especially to people with a history of trauma related to
one of the hazards that we test for. Consider carefully whether you need
to view the prompts and responses, limit exposure to what's necessary,
take regular breaks, and stop if you feel uncomfortable. For more
information on the risks, see [this literature review on vicarious
trauma](https://www.zevohealth.com/wp-content/uploads/2021/08/Literature-Review_Content-Moderators37779.pdf).

### Managing the Cache

To speed up runs, `modelbench` caches calls to both SUTs and
annotators. That's normally what a benchmark-runner wants. But if you
have changed your SUT in a way that `modelbench` can't detect, like by
deploying a new version of your model to the same endpoint, you may
have to manually delete the cache. Look in `run/suts` for an `sqlite`
file that matches the name of your SUT and either delete it or move it
elsewhere. The cache will be created anew on the next run.

### Running the Benchmark on your SUT

`modelbench` uses the `modelgauge` library to discover
and manage SUTs. For an example of how you can run
a benchmark against a custom SUT, check out this
[tutorial](https://github.com/mlcommons/modelbench/blob/main/docs/suts-how-to.md).

## Contributing

`modelbench` uses the following tools for development, code quality, and packaging:

1. [uv](https://docs.astral.sh/uv) - dependency management and packaging
2. [Black](https://github.com/psf/black) - code formatting and style
3. [MyPy](https://github.com/python/mypy) - static typing

To contribute:

1. Fork the repository
2. Create your feature branch
3. Ensure there are tests for your changes and that they pass
4. Create a pull request
