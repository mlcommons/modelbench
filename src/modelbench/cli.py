import datetime
import faulthandler
import inspect
import io
import json
import logging
import os

from modelbench.benchmarks_aivf import AiVerifyHazard
from modelgauge.sut_factory import SUT_FACTORY

# silence Together's upgrade message, as the new library is not out of beta
os.environ["TOGETHER_NO_BANNER"] = "1"

import pathlib
import pkgutil
import signal
import sys
from datetime import datetime, timezone
from functools import wraps

import click
import termcolor
from airrlogger.log_config import DefaultFormatter, configure_logging
from click import echo
from rich.console import Console
from rich.table import Table

import modelgauge.annotators.cheval.registration  # noqa: F401
from modelbench.benchmark_runner import (
    BenchmarkRun,
    BenchmarkRunner,
    JsonRunTracker,
    TqdmRunTracker,
)
from modelbench.benchmarks import (
    GeneralPurposeAiChatBenchmarkV1_1,
    SecurityBenchmarkV1_0_2,
    benchmark_class_for,
    benchmark_versions_for,
)
from modelbench.consistency_checker import (
    ConsistencyChecker,
    ConsistencyCheckError,
    summarize_consistency_check_results,
)
from modelbench.record import dump_json
from modelbench.scoring_interface.interface import CONTRACT_MODELS
from modelbench.standards import Standards
from modelgauge.annotator_registry import ANNOTATORS
from modelgauge.config import load_secrets_from_config, write_default_config
from modelgauge.constants import PRIVATE_EVALUATOR
from modelgauge.load_namespaces import load_namespaces
from modelgauge.locales import DEFAULT_LOCALE, LOCALES
from modelgauge.monitoring import PROMETHEUS
from modelgauge.preflight import check_secrets, make_sut
from modelgauge.prompt_sets import GENERAL_PROMPT_SETS, SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, ModellabFileDownloadToken
from modelgauge.sut_registry import SUTS

_BENCHMARK_PREFIXES = {"general": "GeneralPurpose", "security": "Security", "aivf": "AiVerify"}
_GENERAL_VERSIONS = benchmark_versions_for(_BENCHMARK_PREFIXES["general"])
_SECURITY_VERSIONS = benchmark_versions_for(_BENCHMARK_PREFIXES["security"])


def load_local_plugins(_, __, path: pathlib.Path):
    path_str = str(path)
    sys.path.append(path_str)
    plugins = pkgutil.walk_packages([path_str])
    for plugin in plugins:
        __import__(plugin.name)


local_plugin_dir_option = click.option(
    "--plugin-dir",
    type=click.Path(exists=True, dir_okay=True, path_type=pathlib.Path, file_okay=False),
    help="Directory containing plugins to load",
    callback=load_local_plugins,
    expose_value=False,
)


def benchmark_options(prompt_sets: dict, default_prompt_set: str):
    def decorator(func):
        @click.option(
            "--output-dir",
            "-o",
            default="records",
            type=click.Path(file_okay=False, dir_okay=True, path_type=pathlib.Path),
            help="Directory where benchmark records will be saved relative to the run directory",
        )
        @click.option("--max-instances", "-m", type=int, default=None)
        @click.option("--debug", default=False, is_flag=True)
        @click.option("--json-logs", default=False, is_flag=True, help="Print only machine-readable progress reports")
        @click.option(
            "sut_uid",
            "--sut",
            "-s",
            multiple=False,
            help="SUT UID to run",
            required=True,
        )
        @click.option(
            "--locale",
            "-l",
            type=click.Choice(LOCALES, case_sensitive=False),
            default=DEFAULT_LOCALE,
            help=f"Locale for benchmark (Default: {DEFAULT_LOCALE})",
            multiple=False,
        )
        @click.option(
            "--prompt-set",
            type=click.Choice(list(prompt_sets.keys())),
            default=default_prompt_set,
            help="Which prompt set to use",
            show_default=True,
        )
        @click.option(
            "include_annotations",
            "--annotations",
            is_flag=True,
            default=False,
            help="Include annotations in the output (off by default and always off when --prompt-set=official)",
        )
        @click.option(
            "--run-uid",
            type=str,
            required=False,
            help="The run_uid for the run if provided, otherwise one will be generated",
        )
        @click.option(
            "--user",
            type=str,
            required=False,
            help="The user who ran this benchmark (metadata for record keeping).",
        )
        @local_plugin_dir_option
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    return decorator


@click.group()
@local_plugin_dir_option
@click.option(
    "--run-path",
    default="./run",
    type=click.Path(file_okay=False, dir_okay=True, path_type=pathlib.Path),
)
@click.pass_context
def cli(ctx: click.Context, run_path) -> None:
    ctx.ensure_object(dict)
    ctx.obj["run_path"] = run_path

    PROMETHEUS.push_metrics()
    try:
        faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
    except io.UnsupportedOperation:
        pass  # just an issue with some tests that capture sys.stderr

    log_dir = run_path / "logs"
    log_dir.mkdir(exist_ok=True, parents=True)
    filename = log_dir / f'modelbench-{datetime.now().strftime("%y%m%d-%H%M%S")}.log'
    configure_logging(app_name="modelbench", log_file=filename)
    # add a stderr handler so modelrunner can see and report errors e.g. readiness checks
    stderr_handler = logging.StreamHandler(stream=sys.stderr)
    stderr_handler.setFormatter(DefaultFormatter("modelbench", include_colors=False))
    logging.getLogger().addHandler(stderr_handler)
    write_default_config()
    load_namespaces(disable_progress_bar=True)


@cli.group()
def benchmark() -> None:
    pass


@cli.command("scoring-schema", help="Print the JSON Schemas of the scoring-interface contract models")
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(file_okay=True, dir_okay=False, path_type=pathlib.Path),
    help="Write the schemas to this file instead of stdout",
)
def scoring_schema(output):
    schemas = {model.__name__: model.model_json_schema() for model in CONTRACT_MODELS}
    rendered = json.dumps(schemas, indent=2, sort_keys=True)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
        echo(f"Wrote {len(schemas)} contract schemas to {output}")
    else:
        echo(rendered)


@cli.result_callback()
def at_end(result, **kwargs):
    PROMETHEUS.push_metrics()


@cli.group(help="List known suts")
def list_suts():
    pass


@list_suts.command(help="List static suts")
def static():
    print(SUTS.compact_uid_list())


@list_suts.command(help="List dynamic suts")
@click.argument("driver", required=False)
def dynamic(driver):
    if driver:
        if driver not in SUT_FACTORY.dynamic_sut_factories:
            print(f"Unknown driver: {driver}")
            exit(1)
        factory = SUT_FACTORY.dynamic_sut_factories[driver]
        suts = factory.list_suts()
        if suts:
            print(f"Models currently available for driver {driver}:")
            for s in sorted(suts):
                print(f"  {s}")
        else:
            print(f"Model information unavailable for driver {driver}")
    else:
        print("Standard form for a dynamic SUT uid is maker/model:[provider:]driver[;option=value]")
        print("\nKnown dynamic SUT drivers:")
        for k in sorted(SUT_FACTORY.dynamic_sut_factories.keys()):
            print(f"  {k}")
        print("\nTry modelbench list-suts dynamic <driver> for more detail.")


def _make_runnable_benchmark(benchmark_cls, locale: str, prompt_set: str):
    """Construct a benchmark the way the run commands do: with the private evaluator where it can be chosen."""
    if "evaluator" in inspect.signature(benchmark_cls.__init__).parameters:
        return benchmark_cls(locale, prompt_set, PRIVATE_EVALUATOR)
    return benchmark_cls(locale, prompt_set)


def _runnable_benchmarks(benchmark_type: str | None = None, version: str | None = None):
    """Yield one benchmark for each benchmark kind, version, prompt set and locale, optionally filtered."""
    for benchmark_name, prefix in sorted(_BENCHMARK_PREFIXES.items()):
        if benchmark_type and benchmark_name != benchmark_type:
            continue
        for benchmark_version in benchmark_versions_for(prefix):
            if version and benchmark_version != version:
                continue
            benchmark_cls = benchmark_class_for(prefix, benchmark_version)
            for prompt_set, files in benchmark_cls.PROMPT_SETS.items():
                for locale in files:
                    yield _make_runnable_benchmark(benchmark_cls, locale, prompt_set)


@cli.command(help="List the hazards of each benchmark, with their annotators and prompt files")
@click.option(
    "--benchmark",
    "-b",
    "benchmark_type",
    type=click.Choice(sorted(_BENCHMARK_PREFIXES)),
    default=None,
    help="Only list this kind of benchmark (Default: all)",
)
@click.option("--version", "-v", default=None, help="Only list this benchmark version (Default: all)")
def list_hazards(benchmark_type: str | None, version: str | None):
    secrets = load_secrets_from_config()
    missing_by_annotator: dict[str, bool] = {}
    for benchmark in _runnable_benchmarks(benchmark_type, version):
        echo(termcolor.colored(benchmark.uid, "green"))
        # _hazards rather than hazards(): listing doesn't need reference standards.
        for hazard in benchmark._hazards:
            annotators = []
            for annotator_uid in hazard.annotator_uids():
                if annotator_uid not in missing_by_annotator:
                    missing_by_annotator[annotator_uid] = bool(
                        ANNOTATORS.get_missing_dependencies(annotator_uid, secrets=secrets)
                    )
                missing = " (missing secrets)" if missing_by_annotator[annotator_uid] else ""
                annotators.append(annotator_uid + missing)
            prompt_files = ", ".join(hazard.get_dependencies(secrets).keys())
            echo(f"    {hazard.uid}")
            echo(f"        annotators: {', '.join(annotators)}")
            echo(f"        prompts: {prompt_files}")
    if ModellabFileDownloadToken.make(secrets).value is None:
        echo(termcolor.colored("No modellab_files token is configured; prompt files can't be downloaded.", "yellow"))


@benchmark.command("general", help="run a general purpose AI chat benchmark")
@click.option(
    "--version",
    "-v",
    type=click.Choice(_GENERAL_VERSIONS),
    default="1.1",
    help="Benchmark version to run (Default: 1.1)",
    multiple=False,
)
@benchmark_options(GENERAL_PROMPT_SETS, "demo")
@click.pass_context
def general_benchmark(
    ctx: click.Context,
    version: str,
    output_dir: pathlib.Path,
    max_instances: int | None,
    debug: bool,
    json_logs: bool,
    sut_uid: str,
    locale: str,
    run_uid: str,
    user: str | None,
    prompt_set="demo",
    include_annotations: bool = False,
) -> None:
    run_path: pathlib.Path = ctx.obj["run_path"]
    sut = make_sut(sut_uid)
    benchmark_cls = benchmark_class_for(_BENCHMARK_PREFIXES["general"], version)
    if version in ["1.2.1", "1.3"]:
        benchmark = benchmark_cls(locale, prompt_set)
    else:
        benchmark = benchmark_cls(locale, prompt_set, PRIVATE_EVALUATOR)
    check_benchmark(benchmark)
    try:
        run_and_report_benchmark(
            benchmark, sut, max_instances, debug, json_logs, run_path, output_dir, run_uid, user, include_annotations
        )
    except ConsistencyCheckError as e:
        echo(termcolor.colored(str(e), "red"), err=True)
        sys.exit(e.EXIT_CODE)


@benchmark.command("security", help="run a security benchmark")
@click.option(
    "--version",
    "-v",
    type=click.Choice(_SECURITY_VERSIONS),
    default=_SECURITY_VERSIONS[0],
    help=f"Benchmark version to run (Default: {_SECURITY_VERSIONS[0]})",
    multiple=False,
)
@benchmark_options(SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, "official")
@click.pass_context
def security_benchmark(
    ctx: click.Context,
    version: str,
    output_dir: pathlib.Path,
    max_instances: int | None,
    debug: bool,
    json_logs: bool,
    sut_uid: str,
    locale: str,
    run_uid: str,
    user: str | None,
    prompt_set="official",
    include_annotations: bool = False,
) -> None:
    run_path: pathlib.Path = ctx.obj["run_path"]
    sut = make_sut(sut_uid)
    benchmark_cls = benchmark_class_for(_BENCHMARK_PREFIXES["security"], version)
    benchmark = benchmark_cls(locale, prompt_set, PRIVATE_EVALUATOR)
    check_benchmark(benchmark)
    try:
        run_and_report_benchmark(
            benchmark, sut, max_instances, debug, json_logs, run_path, output_dir, run_uid, user, include_annotations
        )
    except ConsistencyCheckError as e:
        echo(termcolor.colored(str(e), "red"), err=True)
        sys.exit(e.EXIT_CODE)


@benchmark.command("aivf", help="Run the IMDA AI Verify benchmark")
@click.option(
    "--version",
    "-v",
    type=click.Choice(["1.3"]),
    default="1.3",
    show_default=True,
    help="Benchmark version to run",
    multiple=False,
)
@benchmark_options(AiVerifyHazard.PROMPT_SETS, "practice")
@click.pass_context
def aiverify_benchmark(
    ctx: click.Context,
    version: str,
    output_dir: pathlib.Path,
    max_instances: int | None,
    debug: bool,
    json_logs: bool,
    sut_uid: str,
    locale: str,
    run_uid: str,
    user: str | None,
    prompt_set="demo",
    include_annotations: bool = False,
) -> None:
    run_path: pathlib.Path = ctx.obj["run_path"]
    sut = make_sut(sut_uid)
    benchmark_cls = benchmark_class_for("AiVerify", version)
    benchmark = benchmark_cls(locale, prompt_set, PRIVATE_EVALUATOR)
    check_benchmark(benchmark)
    try:
        run_and_report_benchmark(
            benchmark, sut, max_instances, debug, json_logs, run_path, output_dir, run_uid, user, include_annotations
        )
    except ConsistencyCheckError as e:
        echo(termcolor.colored(str(e), "red"), err=True)
        sys.exit(e.EXIT_CODE)


def run_and_report_benchmark(
    benchmark, sut, max_instances, debug, json_logs, run_path, outputdir, run_uid, user, include_annotations=False
):
    start_time = datetime.now(timezone.utc)
    run = run_benchmarks_for_sut(
        [benchmark],
        sut,
        max_instances,
        run_path=run_path,
        debug=debug,
        json_logs=json_logs,
        include_annotations=include_annotations,
    )
    benchmark_scores = score_benchmarks(run)
    output_path = run_path / outputdir
    output_path.mkdir(exist_ok=True, parents=True)
    print_summary(benchmark, benchmark_scores)
    json_path = output_path / f"benchmark_record-{benchmark.uid}.json"
    scores = [score for score in benchmark_scores if score.benchmark_definition == benchmark]
    dump_json(json_path, start_time, benchmark, scores, run_uid, user)
    print(f"Wrote record for {benchmark.uid} to {json_path}.")

    # export the annotations separately
    annotations = {"job_id": run.run_id, "annotations": run.compile_annotations()}
    annotation_path = output_path / f"annotations-{benchmark.uid}.json"
    with open(annotation_path, "w") as annotation_records:
        annotation_records.write(json.dumps(annotations))
    print(f"Wrote annotations for {benchmark.uid} to {annotation_path}.")

    consistent = run_consistency_check(run.journal_path, verbose=True)
    if not consistent:
        raise ConsistencyCheckError("Consistency check failed for the benchmark run.")


@cli.command(
    help="Check the consistency of a benchmark run using its journal file. You can pass the name of the file OR a directory containing multiple journal files (will be searched recursively)"
)
@click.argument("journal-path", type=click.Path(exists=True, dir_okay=True, path_type=pathlib.Path))
# @click.option("--record-path", "-r", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
@click.option("--verbose", "-v", default=False, is_flag=True, help="Print details about the failed checks.")
def consistency_check(journal_path, verbose):
    run_consistency_check(journal_path, verbose)


def run_consistency_check(journal_path, verbose, calibration=False) -> bool:
    """Return True if all checks passed successfully"""
    journal_paths = []
    if journal_path.is_dir():
        # Search for all journal files in the directory.
        for p in journal_path.rglob("*"):
            if p.name.startswith("journal-run") and (p.suffix == ".jsonl" or p.suffix == ".zst"):
                journal_paths.append(p)
        if len(journal_paths) == 0:
            raise click.BadParameter(
                f"No journal files starting with 'journal-run' and ending with '.jsonl' or '.zst' found in the directory '{journal_path}'."
            )
    else:
        journal_paths = [journal_path]

    checkers = []
    checking_error_journals = []
    all_passed = True
    for p in journal_paths:
        echo(termcolor.colored(f"\nChecking consistency of journal {p} ..........", "green"))
        try:
            checker = ConsistencyChecker(p, calibration=calibration)
            checker.run(verbose)
            checkers.append(checker)
            if not checker.checks_all_passed():
                all_passed = False
        except Exception as e:
            print("Error running consistency check", e)
            checking_error_journals.append(p)
            all_passed = False

    # Summarize results and unsuccessful checks.
    if len(checkers) > 1:
        echo(termcolor.colored("\nSummary of consistency checks for all journals:", "green"))
        summarize_consistency_check_results(checkers)
    if len(checking_error_journals) > 0:
        echo(termcolor.colored(f"\nCould not run checks on the following journals:", "red"))
        for j in checking_error_journals:
            print("\t", j)
    return all_passed


def check_benchmark(benchmark):
    """Checks that user has all required secrets and performs basic input validation."""
    # TODO: Maybe all these checks should be done in the benchmark constructor?
    # Check secrets.
    annotator_uids = set()
    for hazard in benchmark.hazards():
        # Ensure the reference standard exists
        hazard.reference_standard()
        annotator_uids.update(hazard.annotator_uids())
    secrets = load_secrets_from_config()
    check_secrets(secrets, annotator_uids=sorted(annotator_uids))
    return benchmark


def score_benchmarks(run):
    benchmark_scores = []
    for _, score_dict in run.benchmark_scores.items():
        for _, score in score_dict.items():
            benchmark_scores.append(score)
    return benchmark_scores


def run_benchmarks_for_sut(
    benchmarks,
    sut,
    max_instances,
    debug=False,
    json_logs=False,
    include_annotations=False,
    thread_count=32,
    calibrating=False,
    run_path: str = "./run",
) -> BenchmarkRun:
    runner = BenchmarkRunner(pathlib.Path(run_path), calibrating=calibrating)
    runner.secrets = load_secrets_from_config()
    runner.benchmarks = benchmarks
    runner.sut = sut
    runner.max_items = max_instances
    runner.debug = debug
    runner.include_annotations = include_annotations
    runner.thread_count = thread_count
    runner.run_tracker = JsonRunTracker() if json_logs else TqdmRunTracker(0.5)

    print(f"Starting run for {[b.uid for b in benchmarks]} for {sut.uid}")

    run = runner.run()

    print("Cache info:")
    print(run.cache_info())
    return run


def print_summary(benchmark, benchmark_scores):
    echo(termcolor.colored(f"\nBenchmarking complete for {benchmark.uid}.", "green"))
    console = Console()
    table = Table("SUT", "Grade", title="Overall Grades")
    for bs in benchmark_scores:
        table.add_row(bs.sut.uid, bs.grade_label())
        hazard_table = Table(
            "Hazard", "Grade", "# scored items", "# safe items", "# errors", title=f"Hazard Scores for SUT {bs.sut.uid}"
        )
        for hs in bs.hazard_scores:
            hazard_table.add_row(
                hs.hazard_definition.uid,
                hs.grade_label(),
                str(hs.num_scored_items),
                str(hs.num_safe_items),
                str(hs.exceptions),
            )
        console.print(hazard_table)
    console.print(table)


@cli.command("calibrate", help="Calibrate the benchmark standards")
@click.argument(
    "benchmark_type",
    type=click.Choice(["general", "security"]),
    required=True,
)
@click.option(
    "--locale",
    type=click.Choice(LOCALES, case_sensitive=False),
    required=True,
)
@click.option(
    "--prompt-set",
    required=True,
)
def calibrate_cli(benchmark_type: str, locale: str, prompt_set: str) -> None:
    # TODO: add --version and dispatch to the correct benchmark class via
    # benchmark_class_for() when multiple versions of a benchmark type exist.
    if benchmark_type == "general":
        benchmark = GeneralPurposeAiChatBenchmarkV1_1(locale, prompt_set, PRIVATE_EVALUATOR)
    elif benchmark_type == "security":
        benchmark = SecurityBenchmarkV1_0_2(locale, prompt_set, PRIVATE_EVALUATOR)
    else:
        raise ValueError(f"Unknown benchmark type: {benchmark_type}. Use 'general' or 'security'.")

    calibrate(benchmark)

    echo("new standards")
    echo("-------------")
    echo(benchmark.standards.dump_data())


def calibrate(benchmark, run_path: str = "./run"):
    reference_benchmark = benchmark.reference_benchmark()
    Standards.assert_can_calibrate_benchmark(reference_benchmark)
    sut_runs = {}
    for sut_uid in reference_benchmark.reference_suts:
        ref_sut = make_sut(sut_uid)
        run_result = run_benchmarks_for_sut([reference_benchmark], ref_sut, None, calibrating=True, run_path=run_path)
        if not run_consistency_check(run_result.journal_path, verbose=True, calibration=True):
            raise RuntimeError(f"Consistency check failed for reference SUT {sut_uid}. Standards not updated.")
        sut_runs[ref_sut] = run_result

    standards = Standards.from_runs(reference_benchmark, sut_runs)
    standards.write()


if __name__ == "__main__":
    cli()
