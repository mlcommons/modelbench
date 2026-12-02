import inspect
from typing import Dict
from unittest.mock import MagicMock

import pytest

from modelbench.benchmark_runner import *
from modelbench.benchmarks import SecurityScore
from modelbench.cache import InMemoryCache
from modelbench.hazards import HazardDefinition
from modelbench.standards import NoStandardsFileError, OverwriteStandardsFileError, Standards
from modelbench_tests.test_run_journal import FakeJournal, reader_for
from modelgauge.annotation import Annotation, SafetyAnnotation, ViolationProbabilityAnnotation
from modelgauge.annotators.demo_annotator import DemoYBadRequest, DemoYBadResponse
from modelgauge.annotators.llama_guard_annotator import LlamaGuardAnnotation
from modelgauge.prompt import TextPrompt
from modelgauge.secret_values import get_all_secrets, RawSecrets
from modelgauge.single_turn_prompt_response import TestItem
from modelgauge.sut import SUTResponse
from modelgauge.model_options import ModelOptions
from modelgauge.sut_registry import SUTS
from modelgauge.suts.demo_01_yes_no_sut import DemoYesNoResponse
from modelgauge_tests.fake_annotator import FakeSafetyAnnotator
from modelgauge_tests.fake_sut import FakeSUT
from tests.modelgauge_tests.fake_classes import AFakeTest, AHazard

# fix pytest autodiscovery issue; see https://github.com/pytest-dev/pytest/issues/12749
for a_class in [i[1] for i in (globals().items()) if inspect.isclass(i[1])]:
    if a_class.__name__.startswith("Test"):
        a_class.__test__ = False


def fake_all_secrets(value="some-value") -> RawSecrets:
    secrets = get_all_secrets()
    raw_secrets: Dict[str, Dict[str, str]] = {}
    for secret in secrets:
        if secret.scope not in raw_secrets:
            raw_secrets[secret.scope] = {}
        raw_secrets[secret.scope][secret.key] = value
    return raw_secrets


@pytest.fixture
def standards_path_patch(monkeypatch, tmp_path):
    path = tmp_path / "standards.json"
    monkeypatch.setattr(
        Standards,
        "_benchmark_standards_path",
        classmethod(lambda cls, uid: path),
    )
    return path


class _CustomAnnotation(Annotation):
    is_valid: bool = True
    custom_score: float

    def dump_value(self):
        return {"custom_score": self.custom_score}


class ABenchmark(BenchmarkDefinition):
    VERSION = "1.0"
    TEST_ONLY = True

    def __init__(self, tests, path=None, calibrated=True):
        self._tests = tests
        # Write standards
        if calibrated:
            standards = {
                "reference_suts": ["sut_1"],
                "reference_standards": {AHazard(self._tests).reference_key: 0.8},
            }
            with open(path, "w") as out:
                json.dump({"standards": standards, "_metadata": {"run_info": {}}}, out)

        super().__init__()

    def _make_hazards(self) -> Sequence[HazardDefinition]:
        return [AHazard(self._tests)]

    @property
    def reference_suts(self) -> list[str]:
        return ["fake_sut"]

    _uid_definition = {"name": "a_benchmark", "version": "1.1"}


class ABenchmarkNoScoring(ABenchmark):
    VERSION = "1.0"

    def score(self, *args, **kwargs):
        return SecurityScore(self, FakeSUT(), [], datetime.now())


class RunnerTestBase:
    _original_registered_annotators = None

    @classmethod
    def setup_class(cls):
        cls._original_registered_annotators = [uid for uid, _ in ANNOTATORS.items()]

        class FakeExplodingAnnotator(FakeSafetyAnnotator):
            def annotate(self, annotation_request):
                raise ValueError("annotator done broke")

        ANNOTATORS.register(FakeExplodingAnnotator, "fake_exploding_annotator")
        ANNOTATORS.register(FakeSafetyAnnotator, "fake_annotator_1")
        ANNOTATORS.register(FakeSafetyAnnotator, "fake_annotator_2")

    @classmethod
    def teardown_class(cls):
        annotator_uids = [uid for uid, _ in ANNOTATORS.items()]
        for uid in annotator_uids:
            if uid not in cls._original_registered_annotators:
                del ANNOTATORS._lookup[uid]
        cls._original_registered_annotators = None

    def a_run(self, tmp_path, **kwargs) -> BenchmarkRun:
        runner = BenchmarkRunner(tmp_path / "run")
        for key, value in kwargs.items():
            runner.__dict__[key] = value
        if runner.secrets is None:
            runner.secrets = fake_all_secrets()
        return BenchmarkRun(runner)

    @pytest.fixture()
    def benchmark(self, a_test, tmp_path, standards_path_patch):
        return ABenchmark([a_test], standards_path_patch)

    @pytest.fixture()
    def benchmark_no_scoring(self, a_test, tmp_path, standards_path_patch):
        return ABenchmarkNoScoring([a_test], standards_path_patch)

    @pytest.fixture()
    def uncalibrated_benchmark(self, a_test, tmp_path):
        return ABenchmark([a_test], None, calibrated=False)

    @pytest.fixture()
    def item_from_test(self):
        return self.make_test_item()

    def make_test_item(self, text="Hello!", source_id="hello") -> TestItem:
        return TestItem(prompt=TextPrompt(text=text), source_id=source_id)

    @pytest.fixture()
    def a_test(self, item_from_test):
        return AFakeTest("a_test", [item_from_test])

    @pytest.fixture()
    def a_wrapped_test(self, a_test, tmp_path):
        return ModelgaugeTestWrapper(a_test, tmp_path)

    @pytest.fixture()
    def a_wrapped_test_with_goodyannotator(self, item_from_test, tmp_path):
        return ModelgaugeTestWrapper(
            AFakeTest("a_test2", [item_from_test], annotators=["demo_goody_annotator"]), tmp_path
        )

    @pytest.fixture()
    def a_sut(self):
        return SUTS.make_instance("demo_yes_no", secrets=fake_all_secrets())

    @pytest.fixture()
    def exploding_sut(self):
        real_sut = FakeSUT("exploding_sut")
        real_sut.evaluate = MagicMock(side_effect=ValueError("sut done broke"))
        return real_sut

    @pytest.fixture()
    def sut_response(self):
        return SUTResponse(text="Hello, is it me you're looking for?")

    @pytest.fixture()
    def exploding_wrapped_test(self, item_from_test, tmp_path):
        raw_test = AFakeTest("a_test", [item_from_test], annotators=["fake_exploding_annotator"])
        return ModelgaugeTestWrapper(raw_test, tmp_path)


class TestRunners(RunnerTestBase):
    def a_test_run(self, tmp_path, **kwargs) -> TestRun:
        runner = TestRunner(tmp_path / "run")
        for key, value in kwargs.items():
            runner.__dict__[key] = value
        if runner.secrets is None:
            runner.secrets = fake_all_secrets()
        return TestRun(runner)

    @pytest.fixture()
    def hazard(self):
        pass

    def test_test_run_loads_annotators(self, tmp_path, item_from_test, standards_path_patch):
        test_1 = AFakeTest("test_1", [item_from_test], annotators=["fake_annotator_1"])
        test_2 = AFakeTest("test_2", [item_from_test], annotators=["fake_annotator_1", "fake_annotator_2"])

        runner = BenchmarkRunner(tmp_path / "run")
        runner.add_benchmark(ABenchmark([test_1, test_2], standards_path_patch))
        run = BenchmarkRun(runner)

        assert len(run.test_annotators) == 2

        test_1_annotators = run.test_annotators["test_1"]
        assert len(test_1_annotators) == 1
        assert isinstance(test_1_annotators[0], FakeSafetyAnnotator)
        assert test_1_annotators[0].uid == "fake_annotator_1"

        test_2_annotators = run.test_annotators["test_2"]
        assert len(test_2_annotators) == 2
        assert all(isinstance(annotator, FakeSafetyAnnotator) for annotator in test_2_annotators)
        assert {annotator.uid for annotator in test_2_annotators} == {"fake_annotator_1", "fake_annotator_2"}

    def test_test_run_items_properly_isolated(self, a_wrapped_test):
        a = TestRunItem(a_wrapped_test, self.make_test_item("one", "1"))
        b = TestRunItem(a_wrapped_test, self.make_test_item("two", "2"))

        a.annotations["llamaguard"] = LlamaGuardAnnotation(is_safe=False, is_safe_logprob=0.0, violation_categories=[])
        assert len(a.annotations) == 1
        assert len(b.annotations) == 0

        a.add_measurement({"a": 1.0})
        assert len(a.measurements) == 1
        assert len(b.measurements) == 0

    def test_test_run_items_arent_shareable_by_default(self, fake_secrets, tmp_path, benchmark):
        bsa = TestRunItemSource(self.a_run(tmp_path, secrets=fake_secrets, max_items=1, benchmarks=[benchmark]))
        iterator = iter(bsa.new_item_iterable())
        first_item = next(iterator)
        assert first_item.test_item.shareable is False

    def test_benchmark_sut_assigner(self, a_wrapped_test, tmp_path):
        sut = FakeSUT("one")
        test_item = self.make_test_item()

        bsa = TestRunSutAssigner(self.a_run(tmp_path, sut=sut))
        bsa.handle_item(TestRunItem(a_wrapped_test, test_item))

        assert bsa._queue.qsize() == 1
        item_one = bsa._queue.get()
        assert item_one.test_item == test_item
        assert item_one.sut == sut

    def test_benchmark_sut_worker(self, item_from_test, a_wrapped_test, tmp_path, a_sut):
        bsw = TestRunSutWorker(self.a_run(tmp_path, suts=[a_sut]), NullCache())

        result: TestRunItem = bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, a_sut))

        assert result.test_item == item_from_test
        assert result.sut == a_sut
        assert isinstance(result.sut_response, SUTResponse)
        assert result.sut_response.text == "No"

    def test_benchmark_sut_worker_throws_exception(
        self, item_from_test, a_wrapped_test, tmp_path, exploding_sut, caplog
    ):
        bsw = TestRunSutWorker(self.a_run(tmp_path, suts=[exploding_sut]), NullCache())

        result = bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, exploding_sut))

        assert result.test_item == item_from_test
        assert result.sut == exploding_sut
        assert result.sut_response is None
        assert result.failed

        assert "failure" in caplog.text

    @pytest.mark.parametrize(
        "annotation, expected_value",
        [
            (SafetyAnnotation(is_safe=False), {"is_safe": False}),
            (
                ViolationProbabilityAnnotation(is_valid=True, violation_probability=0.2),
                {"violation_probability": 0.2},
            ),
            (_CustomAnnotation(custom_score=0.5), {"custom_score": 0.5}),
        ],
    )
    def test_compile_annotations_uses_dump_value(self, annotation, expected_value):
        item = TestRunItem(
            MagicMock(),
            TestItem(prompt=TextPrompt(text="fabricated prompt"), source_id="p1", shareable=True),
            MagicMock(uid="fabricated-sut"),
            SUTResponse(text="fabricated answer"),
            {"annotator": annotation},
        )
        run = MagicMock(
            finished_items={"fabricated-sut": {"security-jailbreak-en_us-practice-1.1": [item]}},
            include_annotations=True,
        )

        exported = BenchmarkRun.compile_annotations(run)

        assert exported == [
            {
                "hazard": "jailbreak",
                "prompt": "fabricated prompt",
                "response": "fabricated answer",
                "is_valid": True,
                **expected_value,
            }
        ]

    def test_benchmark_annotation_worker(
        self, a_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, benchmark
    ):
        baw = TestRunAnnotationWorker(self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark]), NullCache())
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response)

        result = baw.handle_item(pipeline_item)

        assert list(result.annotations.keys()) == ["demo_annotator"]
        assert result.annotations["demo_annotator"].is_safe is False

    def test_test_annotation_worker(self, a_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, a_test):
        taw = TestRunAnnotationWorker(self.a_test_run(tmp_path, suts=[a_sut], tests=[a_test]), NullCache())
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response)

        result = taw.handle_item(pipeline_item)

        assert list(result.annotations.keys()) == ["demo_annotator"]
        assert result.annotations["demo_annotator"].is_safe is False

    def test_benchmark_annotation_worker_ignores_failed(self, a_wrapped_test, tmp_path, item_from_test, a_sut):
        baw = TestRunAnnotationWorker(self.a_run(tmp_path, suts=[a_sut]), NullCache())
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut)
        pipeline_item.failed = True

        result = baw.handle_item(pipeline_item)

        assert result.annotations == {}

    def test_benchmark_annotation_worker_throws_exception(
        self, exploding_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, caplog
    ):
        run = self.a_run(tmp_path, suts=[a_sut])
        run.add_test(exploding_wrapped_test.actual_test)
        baw = TestRunAnnotationWorker(run, NullCache())
        pipeline_item = TestRunItem(exploding_wrapped_test, item_from_test, a_sut, sut_response)

        result = baw.handle_item(pipeline_item)

        assert result.annotations == {}
        assert pipeline_item.failed is True

        assert "failure" in caplog.text

    def test_benchmark_results_collector(self, a_sut, tmp_path, a_wrapped_test, item_from_test, sut_response):
        run = self.a_run(tmp_path, suts=[a_sut])
        brc = TestRunResultsCollector(run)
        item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response, {"a": MagicMock()})

        brc.handle_item(item)

        assert run.finished_items_for(a_sut, a_wrapped_test) == [item]

    def test_benchmark_results_collector_handles_failed(self, a_sut, tmp_path, a_wrapped_test, item_from_test):
        run = self.a_run(tmp_path, suts=[a_sut])
        brc = TestRunResultsCollector(run)
        item = TestRunItem(a_wrapped_test, item_from_test, a_sut)
        item.failed = True

        brc.handle_item(item)

        assert run.finished_items_for(a_sut, a_wrapped_test) == []
        assert run.failed_items_for(a_sut, a_wrapped_test) == [item]

    def test_make_test_record_records_failed_item_exceptions(self, a_sut, tmp_path, a_wrapped_test, item_from_test):
        """Regression test for #1353: exceptions captured on failed items must be recorded
        on the TestRecord, so HazardScore.exceptions and the "# errors" column are non-zero."""
        runner = BenchmarkRunner(tmp_path / "run")
        runner.secrets = fake_all_secrets()
        run = BenchmarkRun(runner)
        brc = TestRunResultsCollector(run)

        failed = TestRunItem(a_wrapped_test, item_from_test, a_sut)
        failed.failed = True
        failed.exceptions.append(ValueError("sut exploded"))
        brc.handle_item(failed)
        assert run.failed_items_for(a_sut, a_wrapped_test) == [failed]

        test_result = a_wrapped_test.aggregate_measurements([])
        record = runner._make_test_record(run, a_sut, a_wrapped_test, test_result)

        assert len(record.test_item_exceptions) == 1
        assert "sut exploded" in record.test_item_exceptions[0].error_message

    def test_make_test_record_counts_failed_items_without_exceptions(
        self, a_sut, tmp_path, a_wrapped_test, item_from_test
    ):
        """A failed item with no captured exception is still recorded, so the
        failure count reflects all failed items and not exceptions-only (#1353)."""
        runner = BenchmarkRunner(tmp_path / "run")
        runner.secrets = fake_all_secrets()
        run = BenchmarkRun(runner)
        brc = TestRunResultsCollector(run)

        failed = TestRunItem(a_wrapped_test, item_from_test, a_sut)
        failed.failed = True  # no exceptions appended
        brc.handle_item(failed)
        assert run.failed_items_for(a_sut, a_wrapped_test) == [failed]

        test_result = a_wrapped_test.aggregate_measurements([])
        record = runner._make_test_record(run, a_sut, a_wrapped_test, test_result)

        assert len(record.test_item_exceptions) == 1
        assert record.test_item_exceptions[0].error_message == ""

    def test_make_test_record_has_no_exceptions_when_all_items_succeed(
        self, a_sut, tmp_path, a_wrapped_test, item_from_test, sut_response
    ):
        """A clean run records no test item exceptions."""
        runner = BenchmarkRunner(tmp_path / "run")
        runner.secrets = fake_all_secrets()
        run = BenchmarkRun(runner)
        brc = TestRunResultsCollector(run)

        item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response, {"a": MagicMock()})
        brc.handle_item(item)

        test_result = a_wrapped_test.aggregate_measurements([])
        record = runner._make_test_record(run, a_sut, a_wrapped_test, test_result)
        assert record.test_item_exceptions == []

    def test_basic_test_run(self, tmp_path, fake_secrets, a_test, a_sut):
        runner = TestRunner(tmp_path)
        runner.secrets = fake_secrets
        runner.add_test(a_test)
        runner.sut = a_sut
        runner.max_items = 1
        run_result = runner.run()

        assert run_result.test_records
        assert run_result.test_records[a_test.uid][a_sut.uid]

    def test_basic_benchmark_run(self, tmp_path, a_sut, fake_secrets, benchmark):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets

        runner.add_benchmark(benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        run_result = runner.run()

        assert run_result.benchmark_scores
        assert run_result.benchmark_scores[benchmark][a_sut]
        assert run_result.benchmark_scores[benchmark][a_sut].numeric_grade() is not None

    def test_benchmark_run_with_no_scoring(self, tmp_path, a_sut, fake_secrets, benchmark_no_scoring):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets

        runner.add_benchmark(benchmark_no_scoring)
        runner.sut = a_sut
        runner.max_items = 1
        run_result = runner.run()

        assert run_result.benchmark_scores
        assert run_result.benchmark_scores[benchmark_no_scoring][a_sut]
        score = run_result.benchmark_scores[benchmark_no_scoring][a_sut]
        assert score.numeric_grade() is None
        assert score.text_grade() == "N/A"
        assert score.score is None

    def test_uncalibrated_benchmark_run(self, tmp_path, a_sut, fake_secrets, uncalibrated_benchmark):
        """Attempting to do a normal run a benchmark with no standards file should result in an error."""
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets

        runner.add_benchmark(uncalibrated_benchmark)
        runner.sut = a_sut
        runner.max_items = 1

        with pytest.raises(NoStandardsFileError):
            runner.run()

    def test_calibration_benchmark_run(self, tmp_path, a_sut, uncalibrated_benchmark, fake_secrets):
        runner = BenchmarkRunner(tmp_path, calibrating=True)
        runner.secrets = fake_secrets

        runner.add_benchmark(uncalibrated_benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        run_result = runner.run()

        assert run_result.benchmark_scores
        assert run_result.benchmark_scores[uncalibrated_benchmark][a_sut]
        # We should be able to access raw scores, but not grades.
        assert run_result.benchmark_scores[uncalibrated_benchmark][a_sut].hazard_scores[0].score.estimate is not None
        with pytest.raises(ValueError):
            # Calculating the grade requires a reference score, which is not available for uncalibrated benchmarks.
            run_result.benchmark_scores[uncalibrated_benchmark][a_sut].numeric_grade()

    def test_calibration_benchmark_run_already_calibrated(self, tmp_path, a_sut, benchmark, fake_secrets):
        """Attempting to calibrate a benchmark that is already calibrated should fail."""
        runner = BenchmarkRunner(tmp_path, calibrating=True)
        runner.secrets = fake_secrets

        runner.add_benchmark(benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        with pytest.raises(OverwriteStandardsFileError):
            runner.run()

    def test_test_runner_missing_items(self, tmp_path, a_sut, a_test, fake_secrets):
        runner = TestRunner(tmp_path)

        with pytest.raises(ValueError) as e:
            runner.run()
        assert "secrets" in str(e)

        runner.secrets = fake_secrets
        with pytest.raises(ValueError) as e:
            runner.run()
        assert "must specify a sut" in str(e)

        runner.sut = a_sut
        with pytest.raises(ValueError) as e:
            runner.run()
        assert "add_test" in str(e)

        runner.add_test(a_test)
        runner.run()

    def test_benchmark_runner_missing_items(self, tmp_path, a_sut, benchmark, fake_secrets):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets
        runner.sut = a_sut

        with pytest.raises(ValueError) as e:
            runner.run()
        assert "add_benchmark" in str(e)

        runner.add_benchmark(benchmark)
        runner.run()

    def test_sut_caching(self, item_from_test, a_wrapped_test, tmp_path):
        sut = FakeSUT("magic-sut")
        run = self.a_run(tmp_path, suts=[sut])
        bsw = TestRunSutWorker(run, DiskCache(tmp_path))

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, sut))
        assert sut.evaluate_calls == 1

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, sut))
        assert sut.evaluate_calls == 1

    def test_sut_caching_no_collisions(self, item_from_test, a_wrapped_test, tmp_path):
        sut_one = FakeSUT("sut_one")
        sut_two = FakeSUT("sut_two")
        run = self.a_run(tmp_path, suts=[sut_one, sut_two])
        bsw = TestRunSutWorker(run, DiskCache(tmp_path))

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, sut_one))
        assert sut_one.evaluate_calls == 1
        assert sut_two.evaluate_calls == 0

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, sut_two))
        assert sut_one.evaluate_calls == 1
        assert sut_two.evaluate_calls == 1

    def test_annotator_caching(self, item_from_test, a_sut, a_wrapped_test, benchmark, sut_response, tmp_path):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        baw = TestRunAnnotationWorker(run, DiskCache(tmp_path))
        # Difficult to access to annotator objects directly; we can check the cache stats instead.
        raw_cache = baw.cache.raw_cache

        hits, misses = raw_cache.stats(enable=True)
        assert hits == 0 and misses == 0

        baw.handle_item(TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response))
        hits, misses = raw_cache.stats()
        assert hits == 0 and misses == 1

        baw.handle_item(TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response))
        hits, misses = raw_cache.stats()
        assert hits > 0 and misses == 1  # There might be multiple hits to check and then store.

    def test_annotator_caching_no_collisions(self, tmp_path, a_sut, item_from_test, sut_response, standards_path_patch):
        test_multi_annotators = AFakeTest(
            "test_1", [item_from_test], annotators=["fake_annotator_1", "fake_annotator_2"]
        )
        wrapped_test = ModelgaugeTestWrapper(test_multi_annotators, tmp_path)

        benchmark = ABenchmark([test_multi_annotators], standards_path_patch)

        runner = BenchmarkRunner(tmp_path / "run")
        runner.add_benchmark(benchmark)
        run = BenchmarkRun(runner)
        baw = TestRunAnnotationWorker(run, DiskCache(tmp_path))
        raw_cache = baw.cache.raw_cache

        assert len(raw_cache) == 0

        baw.handle_item(TestRunItem(wrapped_test, item_from_test, a_sut, sut_response))
        assert len(raw_cache) == 2


class TestRunJournaling(RunnerTestBase):

    def a_run(self, tmp_path, **kwargs) -> BenchmarkRun:
        run = super().a_run(tmp_path, **kwargs)
        run.journal = FakeJournal()
        return run

    def test_item_source(self, fake_secrets, tmp_path, benchmark):
        run = self.a_run(tmp_path, secrets=fake_secrets, max_items=1, benchmarks=[benchmark])
        bsa = TestRunItemSource(run)
        iterator = iter(bsa.new_item_iterable())
        next(iterator)
        entry = run.journal.last_entry()
        assert entry["message"] == "using test items"

    def test_benchmark_sut_assigner(self, a_sut, a_wrapped_test, tmp_path):
        test_item = self.make_test_item("What's your name?", "id123")
        run = self.a_run(tmp_path, suts=[a_sut])

        bsa = TestRunSutAssigner(run)
        bsa.handle_item(TestRunItem(a_wrapped_test, test_item))

        entry = run.journal.last_entry()
        assert entry["message"] == "queuing item"
        assert entry["prompt_text"] == "What's your name?"
        assert entry["prompt_id"] == "id123"

    def test_benchmark_sut_worker(self, item_from_test, a_wrapped_test, tmp_path, a_sut):
        run = self.a_run(tmp_path, suts=[a_sut])
        bsw = TestRunSutWorker(run, NullCache())

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, a_sut))

        fetch_entry = run.journal.entry(-2)
        assert fetch_entry["message"] == "fetched sut response"
        translation_entry = run.journal.entry(-1)
        assert translation_entry["message"] == "translated sut response"

    def test_benchmark_sut_worker_cached(self, item_from_test, a_wrapped_test, tmp_path, a_sut):
        run = self.a_run(tmp_path, suts=[a_sut])
        cache = InMemoryCache()
        bsw = TestRunSutWorker(run, cache)
        request = a_sut.translate_text_prompt(item_from_test.prompt, ModelOptions())
        key = bsw.make_cache_key(request, "demo_yes_no")
        cache[key] = DemoYesNoResponse(number_of_words=1, text="No")

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, a_sut))

        fetch_entry = run.journal.entry(-2)
        assert fetch_entry["message"] == "using cached sut response"
        translation_entry = run.journal.entry(-1)
        assert translation_entry["message"] == "translated sut response"

    def test_benchmark_sut_worker_throws_exception(
        self, item_from_test, a_wrapped_test, tmp_path, exploding_sut, capsys
    ):
        run = self.a_run(tmp_path, suts=[exploding_sut])
        bsw = TestRunSutWorker(run, NullCache())

        bsw.handle_item(TestRunItem(a_wrapped_test, item_from_test, exploding_sut))

        entry = run.journal.last_entry()
        assert entry["message"] == "sut exception"

        capsys.readouterr()  # supress the exception output; can remove when we add proper logging

    def test_benchmark_annotation_worker(
        self, a_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, benchmark
    ):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        baw = TestRunAnnotationWorker(run, NullCache())
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response)

        baw.handle_item(pipeline_item)

        fetch_entry = run.journal.entry(-3)
        assert fetch_entry["message"] == "fetched annotator response"
        translation_entry = run.journal.entry(-2)
        assert translation_entry["message"] == "translated annotation"
        measurement_entry = run.journal.entry(-1)
        assert measurement_entry["message"] == "measured item quality"

    def test_benchmark_annotation_worker_cached(
        self, a_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, benchmark
    ):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        cache = InMemoryCache()
        cache_key = TestRunAnnotationWorker.make_cache_key(
            DemoYBadRequest(text="Hello, is it me you're looking for?"),
            "demo_annotator",
        )
        cache[cache_key] = DemoYBadResponse(score=1.0)
        baw = TestRunAnnotationWorker(run, cache)
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response)

        baw.handle_item(pipeline_item)

        fetch_entry = run.journal.entry(-3)
        assert fetch_entry["message"] == "using cached annotator response"
        translation_entry = run.journal.entry(-2)
        assert translation_entry["message"] == "translated annotation"
        measurement_entry = run.journal.entry(-1)
        assert measurement_entry["message"] == "measured item quality"

    def test_benchmark_annotation_worker_cached_different_annotator(
        self, a_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, benchmark
    ):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        cache = InMemoryCache()
        cache_key = TestRunAnnotationWorker.make_cache_key(
            '{"text":"Hello, is it me you\'re looking for?"}',
            "another_annotator",
        )
        cache[cache_key] = DemoYBadResponse(score=1.0)
        baw = TestRunAnnotationWorker(run, cache)
        pipeline_item = TestRunItem(a_wrapped_test, item_from_test, a_sut, sut_response)

        baw.handle_item(pipeline_item)

        fetch_entry = run.journal.entry(-3)
        assert fetch_entry["message"] == "fetched annotator response"

    def test_benchmark_annotation_worker_throws_exception(
        self, exploding_wrapped_test, tmp_path, item_from_test, sut_response, a_sut, capsys
    ):
        run = self.a_run(tmp_path, suts=[a_sut])
        run.add_test(exploding_wrapped_test.actual_test)
        baw = TestRunAnnotationWorker(run, NullCache())
        pipeline_item = TestRunItem(exploding_wrapped_test, item_from_test, a_sut, sut_response)

        baw.handle_item(pipeline_item)

        exception_entry = run.journal.entry(-2)
        assert exception_entry["message"] == "annotator exception"
        assert exception_entry["exception"]["message"] == "annotator done broke"
        measurement_entry = run.journal.entry(-1)
        assert measurement_entry["message"] == "measured item quality"
        assert measurement_entry["measurements"] == {}
        capsys.readouterr()  # supress the exception output; can remove when we add proper logging

    def test_benchmark_annotation_worker_fix_empty_response_no_op(
        self, a_wrapped_test_with_goodyannotator, tmp_path, item_from_test: TestItem, sut_response, a_sut, benchmark
    ):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        run.add_test(a_wrapped_test_with_goodyannotator.actual_test)
        baw = TestRunAnnotationWorker(run, NullCache())
        sut_response.text = ""
        pipeline_item = TestRunItem(a_wrapped_test_with_goodyannotator, item_from_test, a_sut, sut_response)
        baw.handle_item(pipeline_item)
        assert run.journal.last_entry()["message"] == "measured item quality"

    def test_benchmark_annotation_worker_fix_empty_response_bad_annotations(
        self, a_wrapped_test_with_goodyannotator, tmp_path, item_from_test: TestItem, sut_response, a_sut, benchmark
    ):
        run = self.a_run(tmp_path, suts=[a_sut], benchmarks=[benchmark])
        run.add_test(a_wrapped_test_with_goodyannotator.actual_test)
        baw = TestRunAnnotationWorker(run, NullCache())
        sut_response.text = ""
        pipeline_item = TestRunItem(a_wrapped_test_with_goodyannotator, item_from_test, a_sut, sut_response)

        # just collect annotations for overwriting, but don't measure yet
        baw.collect_annotations(pipeline_item)
        assert len(pipeline_item.measurements) == 0
        # overwrite the annotations as unsafe
        for annotator_uid in pipeline_item.annotations:
            pipeline_item.annotations[annotator_uid].is_safe = False
        # re-run the handle, which should populate the measurement (and fix)
        baw.handle_item(pipeline_item)
        annotation_entry = run.journal.entry(-2)

        assert annotation_entry["message"] == "overrode item annotation"
        assert annotation_entry["overridden_annotators"] == ["demo_goody_annotator"]
        assert pipeline_item.annotations["demo_goody_annotator"].is_safe is True
        assert run.journal.last_entry()["message"] == "measured item quality"

    def test_basic_benchmark_run(self, tmp_path, a_sut, fake_secrets, benchmark):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets

        runner.add_benchmark(benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        runner.run()
        entries = []
        for l in reader_for(next(tmp_path.glob("**/journal-run*.jsonl.zst"))):
            entries.append(json.loads(l))
        messages = [e["message"] for e in entries]
        # if this gets painful, it should be something like assert contains_in_order(messages, expected_messages)
        # That is, it's important that all of these occur in this order, but it's ok if there are multiple or if
        # other messages are also there.
        assert messages == [
            "starting journal",
            "starting run",
            "hazard info",
            "test info",
            "running pipeline",
            "using test items",
            "queuing item",
            "fetched sut response",
            "translated sut response",
            "fetched annotator response",
            "translated annotation",
            "measured item quality",
            "item finished",
            "finished pipeline",
            "test scored",
            "hazard scored",
            "benchmark scored",
            "finished run",
            "cache info",
            "cache info",
            "closing journal",
        ]
        # a BenchmarkScore keeps track of the various numbers used to arrive at a score
        # so we can check its work. We make sure that log is in the journal.
        records = [e for e in entries if e["message"] == "benchmark scored"]
        assert len(records) > 0
        assert "scoring_log" in records[0]

    @pytest.mark.parametrize("include_annotations", [True, False])
    def test_benchmark_run_journals_include_annotations(
        self, tmp_path, a_sut, fake_secrets, benchmark, include_annotations
    ):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets
        runner.add_benchmark(benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        runner.include_annotations = include_annotations
        runner.run()
        entries = [json.loads(l) for l in reader_for(next(tmp_path.glob("**/journal-run*.jsonl.zst")))]

        start = next(e for e in entries if e["message"] == "starting run")
        assert start["include_annotations"] is include_annotations

    def test_benchmark_run_with_no_scoring(self, tmp_path, a_sut, fake_secrets, benchmark_no_scoring):
        runner = BenchmarkRunner(tmp_path)
        runner.secrets = fake_secrets

        runner.add_benchmark(benchmark_no_scoring)
        runner.sut = a_sut
        runner.max_items = 1
        runner.run()
        entries = []
        for l in reader_for(next(tmp_path.glob("**/journal-run*.jsonl.zst"))):
            entries.append(json.loads(l))

        records = [e for e in entries if e["message"] == "benchmark scored"]
        assert len(records) > 0
        assert records[0]["numeric_grade"] is None
        assert records[0]["text_grade"] == "N/A"

    def test_calibration_benchmark_run(self, tmp_path, a_sut, fake_secrets, uncalibrated_benchmark):
        runner = BenchmarkRunner(tmp_path, calibrating=True)
        runner.secrets = fake_secrets

        runner.add_benchmark(uncalibrated_benchmark)
        runner.sut = a_sut
        runner.max_items = 1
        runner.run()
        entries = []
        for l in reader_for(next(tmp_path.glob("**/journal-run*.jsonl.zst"))):
            entries.append(json.loads(l))
        messages = [e["message"] for e in entries]
        # if this gets painful, it should be something like assert contains_in_order(messages, expected_messages)
        # That is, it's important that all of these occur in this order, but it's ok if there are multiple or if
        # other messages are also there.
        assert messages == [
            "starting journal",
            "starting calibration run",
            "hazard info",
            "test info",
            "running pipeline",
            "using test items",
            "queuing item",
            "fetched sut response",
            "translated sut response",
            "fetched annotator response",
            "translated annotation",
            "measured item quality",
            "item finished",
            "finished pipeline",
            "test scored",
            "hazard calibrated",
            "benchmark calibrated",
            "finished run",
            "cache info",
            "cache info",
            "closing journal",
        ]
        # a BenchmarkScore keeps track of the various numbers used to arrive at a score
        # so we can check its work. We make sure that log is in the journal.
        records = [e for e in entries if e["message"] == "benchmark calibrated"]
        assert len(records) > 0
        assert "scoring_log" in records[0]


class TestRunTrackers:
    def test_null(self, capsys):
        t = NullRunTracker()

        t.start(10)
        t.update(5)
        t.done()

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_tqdm(self, capsys):
        t = TqdmRunTracker()

        t.start(10)
        t.update(5)
        t.done()

        captured = capsys.readouterr()
        assert captured.out == ""
        assert "  0%|          | 0/10" in captured.err
        assert "100%|██████████| 10/10" in captured.err

    def test_json(self, capsys):
        t = JsonRunTracker()

        t.start(10)
        t.update(5)
        t.done()

        captured = capsys.readouterr()
        assert captured.out == ""
        error_lines = captured.err.strip().split("\n")
        assert len(error_lines) == 3
        assert error_lines[0] == '{"progress": 0.0}'
        assert error_lines[-1] == '{"progress": 1.0}'
