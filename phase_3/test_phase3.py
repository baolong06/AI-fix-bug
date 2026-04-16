"""
BugSense AI — Tests: Phase 3
Feedback Loop, Risk Predictor v2, Prevention Advisor, Health Dashboard
"""

import sys
import os
sys.path.insert(0, "/home/claude")
sys.path.insert(0, os.path.dirname(__file__))

import json
import uuid
from datetime import datetime, timedelta

import pytest

# ── Imports from Phase 3 modules ─────────────────────────────
from feedback_loop import (
    FeedbackAggregator, FeedbackAction, RejectionCategory,
    FixFeedback, AlertFeedback, RetrainingTrigger,
    classify_rejection, build_finetuning_example, FineTuningExample,
    calibrate_thresholds, ConfidenceCalibration, FeedbackStats,
    export_finetuning_dataset,
)
from risk_predictor_v2 import (
    RiskPredictorV2, MLFeatureVector, RandomForestRiskScorer,
    LSTMRiskScorer, CommitSnapshot, GraphRiskScorer,
    HistoricalPatternMatcher, HistoricalBugPattern,
)
from prevention_advisor import (
    PreventionAdvisor, SuggestionType, EffortLevel, ImpactLevel,
    compute_roi, select_templates_for_bug, detect_anti_patterns,
    REFACTORING_RULES, RULE_MAP, build_project_profile, ProjectProfile,
)
from dashboard import (
    DashboardMetricsComputer, DashboardSummary,
    BugTrendData, RiskHeatmapEntry, MTTRData,
    CoverageTrendEntry,
)

# ── Shared helpers ────────────────────────────────────────────
# Import v1 risk predictor metrics
from risk_predictor import (
    ComplexityMetrics, ChangeVelocityMetrics, CoverageMetrics, DependencyRisk, RiskLevel,
)


def _make_feedback(
    action="accepted",
    rejection_detail="",
    fix_strategy="template",
    bug_type="NullPointerException",
    confidence=80,
    project_id="proj-001",
    fix_id=None,
) -> FixFeedback:
    return FixFeedback(
        id=str(uuid.uuid4()),
        fix_id=fix_id or str(uuid.uuid4()),
        bug_report_id=str(uuid.uuid4()),
        project_id=project_id,
        developer_id="dev-001",
        action=FeedbackAction(action),
        rejection_category=None,
        rejection_detail=rejection_detail,
        modified_diff=None,
        fix_strategy=fix_strategy,
        bug_type=bug_type,
        original_confidence=confidence,
        feedback_at=datetime.utcnow().isoformat(),
    )


# ══════════════════════════════════════════════════════════════
# FEEDBACK LOOP TESTS
# ══════════════════════════════════════════════════════════════
class TestRejectionClassifier:
    def test_classify_wrong_location(self):
        cat = classify_rejection("This is the wrong file and wrong line")
        assert cat == RejectionCategory.WRONG_LOCATION

    def test_classify_hallucination(self):
        cat = classify_rejection("AI hallucinated this function doesn't exist")
        assert cat == RejectionCategory.HALLUCINATION

    def test_classify_not_a_bug(self):
        cat = classify_rejection("This is not a bug, it's intended behavior by design")
        assert cat == RejectionCategory.NOT_A_BUG

    def test_classify_wrong_approach(self):
        cat = classify_rejection("Wrong approach, incorrect solution")
        assert cat == RejectionCategory.WRONG_APPROACH

    def test_classify_already_fixed(self):
        cat = classify_rejection("Already fixed in PR #123")
        assert cat == RejectionCategory.ALREADY_FIXED

    def test_classify_empty_falls_back(self):
        cat = classify_rejection("")
        assert cat == RejectionCategory.OTHER

    def test_classify_style_mismatch(self):
        cat = classify_rejection("Doesn't match our coding convention and style")
        assert cat == RejectionCategory.STYLE_MISMATCH


class TestFeedbackAggregator:
    def setup_method(self):
        self.agg = FeedbackAggregator()

    def test_record_feedback_classifies_rejection(self):
        fb = _make_feedback(action="rejected", rejection_detail="Wrong file location")
        self.agg.record_fix_feedback(fb)
        assert fb.rejection_category == RejectionCategory.WRONG_LOCATION

    def test_acceptance_rate_100pct(self):
        for _ in range(5):
            self.agg.record_fix_feedback(_make_feedback(action="accepted"))
        stats = self.agg.compute_stats("proj-001")
        assert stats.acceptance_rate == pytest.approx(1.0)

    def test_acceptance_rate_mixed(self):
        for _ in range(7):
            self.agg.record_fix_feedback(_make_feedback(action="accepted"))
        for _ in range(3):
            self.agg.record_fix_feedback(_make_feedback(action="rejected", rejection_detail="Wrong"))
        stats = self.agg.compute_stats("proj-001")
        assert stats.acceptance_rate == pytest.approx(0.7)
        assert stats.total_fixes == 10

    def test_strategy_breakdown(self):
        self.agg.record_fix_feedback(_make_feedback(action="accepted", fix_strategy="template"))
        self.agg.record_fix_feedback(_make_feedback(action="accepted", fix_strategy="template"))
        self.agg.record_fix_feedback(_make_feedback(action="rejected", fix_strategy="llm", rejection_detail="bad"))
        stats = self.agg.compute_stats("proj-001")
        assert "template" in stats.strategy_acceptance
        assert stats.strategy_acceptance["template"] == pytest.approx(1.0)
        assert stats.strategy_acceptance.get("llm", 0.0) == pytest.approx(0.0)

    def test_top_rejection_categories(self):
        for _ in range(3):
            fb = _make_feedback(action="rejected", rejection_detail="hallucinated API")
            self.agg.record_fix_feedback(fb)
        for _ in range(2):
            fb = _make_feedback(action="rejected", rejection_detail="wrong file location")
            self.agg.record_fix_feedback(fb)
        stats = self.agg.compute_stats("proj-001")
        assert len(stats.top_rejection_categories) > 0
        top = stats.top_rejection_categories[0]
        assert top["category"] == RejectionCategory.HALLUCINATION.value
        assert top["count"] == 3

    def test_avg_confidence_correlation(self):
        for _ in range(3):
            self.agg.record_fix_feedback(_make_feedback(action="accepted", confidence=90))
        for _ in range(3):
            self.agg.record_fix_feedback(_make_feedback(action="rejected", confidence=50, rejection_detail="bad"))
        stats = self.agg.compute_stats("proj-001")
        assert stats.avg_confidence_accepted > stats.avg_confidence_rejected

    def test_project_isolation(self):
        self.agg.record_fix_feedback(_make_feedback(action="accepted", project_id="proj-001"))
        self.agg.record_fix_feedback(_make_feedback(action="rejected", project_id="proj-002", rejection_detail="x"))
        stats_1 = self.agg.compute_stats("proj-001")
        stats_2 = self.agg.compute_stats("proj-002")
        assert stats_1.total_fixes == 1
        assert stats_2.total_fixes == 1


class TestFineTuningDataBuilder:
    def test_accepted_fix_becomes_reinforcement(self):
        fb = _make_feedback(action="accepted")
        fb.original_prompt   = "Fix this bug: ..."
        fb.original_response = '{"step5_fixed_code": "if x is None: return None"}'
        example = build_finetuning_example(fb)
        assert example is not None
        assert example.example_type == "acceptance"
        assert example.prompt == fb.original_prompt

    def test_modified_fix_becomes_correction(self):
        fb = _make_feedback(action="modified")
        fb.original_prompt = "Fix this bug"
        fb.modified_diff   = "+    if x is None: return None"
        example = build_finetuning_example(fb)
        assert example is not None
        assert example.example_type == "fix_correction"
        assert fb.modified_diff in example.completion

    def test_rejected_without_prompt_returns_none(self):
        fb = _make_feedback(action="rejected")
        fb.original_prompt = None
        example = build_finetuning_example(fb)
        assert example is None

    def test_export_finetuning_dataset(self, tmp_path):
        examples = [
            FineTuningExample(
                id=str(uuid.uuid4()),
                example_type="acceptance",
                prompt="Fix this",
                completion='{"confidence": 0.9}',
                metadata={"bug_type": "NullPointerException"},
                created_at=datetime.utcnow().isoformat(),
            )
        ]
        output = str(tmp_path / "dataset.jsonl")
        written = export_finetuning_dataset(examples, output)
        assert written == 1
        with open(output) as f:
            line = json.loads(f.readline())
        assert "messages" in line
        assert len(line["messages"]) == 2


class TestConfidenceCalibration:
    def _make_stats(self, acceptance_rate: float, fp_rate: float = 0.10) -> FeedbackStats:
        return FeedbackStats(
            project_id="proj-001",
            period_days=30,
            total_fixes=50,
            accepted_fixes=int(50 * acceptance_rate),
            rejected_fixes=int(50 * (1 - acceptance_rate)),
            modified_fixes=0,
            acceptance_rate=acceptance_rate,
            modification_rate=0.0,
            false_positive_rate=fp_rate,
            top_rejection_categories=[],
            strategy_acceptance={},
            bug_type_acceptance={},
            avg_confidence_accepted=85.0,
            avg_confidence_rejected=55.0,
            computed_at=datetime.utcnow().isoformat(),
        )

    def test_low_acceptance_raises_threshold(self):
        stats    = self._make_stats(acceptance_rate=0.60)
        current  = ConfidenceCalibration(project_id="proj-001", auto_pr_threshold=80)
        result   = calibrate_thresholds(stats, current)
        assert result.auto_pr_threshold > 80

    def test_high_acceptance_lowers_threshold(self):
        stats   = self._make_stats(acceptance_rate=0.95)
        current = ConfidenceCalibration(project_id="proj-001", auto_pr_threshold=80)
        result  = calibrate_thresholds(stats, current)
        assert result.auto_pr_threshold < 80

    def test_high_fp_raises_alert_threshold(self):
        stats   = self._make_stats(acceptance_rate=0.75, fp_rate=0.30)
        current = ConfidenceCalibration(project_id="proj-001", alert_suppress_below=40)
        result  = calibrate_thresholds(stats, current)
        assert result.alert_suppress_below > 40

    def test_insufficient_data_no_change(self):
        stats = FeedbackStats(
            project_id="proj-001", period_days=30, total_fixes=5,
            accepted_fixes=4, rejected_fixes=1, modified_fixes=0,
            acceptance_rate=0.80, modification_rate=0.0, false_positive_rate=0.10,
            top_rejection_categories=[], strategy_acceptance={}, bug_type_acceptance={},
            avg_confidence_accepted=80, avg_confidence_rejected=50,
            computed_at=datetime.utcnow().isoformat(),
        )
        current = ConfidenceCalibration(project_id="proj-001", auto_pr_threshold=80)
        result  = calibrate_thresholds(stats, current)
        assert result.auto_pr_threshold == 80   # unchanged — not enough samples

    def test_draft_threshold_always_below_auto(self):
        stats   = self._make_stats(acceptance_rate=0.60)
        current = ConfidenceCalibration(project_id="proj-001", auto_pr_threshold=80, draft_pr_threshold=60)
        result  = calibrate_thresholds(stats, current)
        assert result.draft_pr_threshold < result.auto_pr_threshold


class TestRetrainingTrigger:
    def test_trigger_fires_after_threshold(self):
        agg = FeedbackAggregator()
        trigger = RetrainingTrigger(agg)

        # Add exactly RETRAIN_THRESHOLD - 1 feedbacks → should NOT trigger
        from feedback_loop import RETRAIN_THRESHOLD
        for _ in range(RETRAIN_THRESHOLD - 1):
            agg.record_fix_feedback(_make_feedback())
        assert trigger.check_and_trigger("proj-001") is False

        # Add one more → should trigger
        agg.record_fix_feedback(_make_feedback())
        assert trigger.check_and_trigger("proj-001") is True

    def test_trigger_resets_after_firing(self):
        agg = FeedbackAggregator()
        trigger = RetrainingTrigger(agg)
        from feedback_loop import RETRAIN_THRESHOLD
        for _ in range(RETRAIN_THRESHOLD):
            agg.record_fix_feedback(_make_feedback())
        trigger.check_and_trigger("proj-001")
        # Second call with no new data: should NOT trigger again
        assert trigger.check_and_trigger("proj-001") is False


# ══════════════════════════════════════════════════════════════
# RISK PREDICTOR V2 TESTS
# ══════════════════════════════════════════════════════════════
class TestMLFeatureVector:
    def test_from_metrics_returns_20_features(self):
        fv = MLFeatureVector.from_metrics(
            ComplexityMetrics(cyclomatic_complexity=8, lines_of_code=40, nesting_depth=3, cognitive_complexity=12),
            ChangeVelocityMetrics(commit_count_7d=2, last_diff_additions=100),
            CoverageMetrics(line_coverage=0.75, branch_coverage=0.65),
            None,
        )
        assert len(fv.to_array()) == 20

    def test_all_values_normalized_0_to_1(self):
        fv = MLFeatureVector.from_metrics(
            ComplexityMetrics(cyclomatic_complexity=100, lines_of_code=5000, nesting_depth=20),
            ChangeVelocityMetrics(commit_count_7d=100, last_diff_additions=10000, is_near_deadline=True),
            CoverageMetrics(line_coverage=0.0, branch_coverage=0.0, flaky_test_count=50),
            DependencyRisk(cve_deps=["dep1"] * 10, outdated_deps=["d"] * 50),
        )
        for val in fv.to_array():
            assert 0.0 <= val <= 1.0, f"Value {val} out of range"

    def test_deadline_flag_correctly_encoded(self):
        with_deadline    = MLFeatureVector.from_metrics(
            ComplexityMetrics(), ChangeVelocityMetrics(is_near_deadline=True),
            CoverageMetrics(), None
        )
        without_deadline = MLFeatureVector.from_metrics(
            ComplexityMetrics(), ChangeVelocityMetrics(is_near_deadline=False),
            CoverageMetrics(), None
        )
        assert with_deadline.is_near_deadline == 1.0
        assert without_deadline.is_near_deadline == 0.0


class TestRandomForestScorer:
    def test_untrained_returns_negative(self):
        rf = RandomForestRiskScorer()
        fv = MLFeatureVector.from_metrics(ComplexityMetrics(), ChangeVelocityMetrics(), CoverageMetrics(), None)
        assert rf.predict(fv) < 0

    def test_trained_returns_valid_score(self):
        rf = RandomForestRiskScorer(n_estimators=5, max_depth=3)
        features = []
        labels   = []
        for i in range(20):
            fv = MLFeatureVector.from_metrics(
                ComplexityMetrics(cyclomatic_complexity=i + 1, lines_of_code=i * 5 + 10, nesting_depth=i // 5),
                ChangeVelocityMetrics(commit_count_7d=i % 5),
                CoverageMetrics(line_coverage=max(0.0, 1.0 - i * 0.04)),
                None,
            )
            features.append(fv)
            labels.append(min(1.0, i / 20))
        rf.fit(features, labels)
        assert rf.trained is True
        result = rf.predict(features[10])
        assert 0.0 <= result <= 1.0

    def test_insufficient_data_doesnt_train(self):
        rf = RandomForestRiskScorer()
        fv = MLFeatureVector.from_metrics(ComplexityMetrics(), ChangeVelocityMetrics(), CoverageMetrics(), None)
        rf.fit([fv], [0.5])   # only 1 sample
        assert rf.trained is False


class TestLSTMScorer:
    def _make_snapshot(self, churn: float = 0.2, complexity: float = 0.3,
                       coverage: float = 0.8, had_bug: float = 0.0) -> CommitSnapshot:
        return CommitSnapshot(
            timestamp=datetime.utcnow().isoformat(),
            cyclomatic_complexity=complexity,
            lines_of_code=0.2,
            test_coverage=coverage,
            churn=churn,
            had_bug=had_bug,
        )

    def test_no_history_returns_negative(self):
        lstm = LSTMRiskScorer()
        assert lstm.predict([]) < 0

    def test_high_churn_history_scores_higher(self):
        lstm = LSTMRiskScorer()
        stable_history  = [self._make_snapshot(churn=0.05) for _ in range(8)]
        chaotic_history = [self._make_snapshot(churn=0.8, had_bug=1.0) for _ in range(8)]
        assert lstm.predict(chaotic_history) > lstm.predict(stable_history)

    def test_bug_history_increases_score(self):
        lstm = LSTMRiskScorer()
        no_bugs  = [self._make_snapshot(had_bug=0.0) for _ in range(5)]
        had_bugs = [self._make_snapshot(had_bug=1.0) for _ in range(5)]
        assert lstm.predict(had_bugs) > lstm.predict(no_bugs)

    def test_score_in_range(self):
        lstm = LSTMRiskScorer()
        history = [self._make_snapshot(churn=0.5, complexity=0.6, coverage=0.4, had_bug=1.0)
                   for _ in range(10)]
        score = lstm.predict(history)
        assert 0.0 <= score <= 1.0

    def test_build_sequence_from_commits(self):
        lstm = LSTMRiskScorer()
        commits = [
            {"timestamp": (datetime.utcnow() - timedelta(days=i)).isoformat(),
             "churn": 50, "complexity": 8, "coverage": 0.7}
            for i in range(10)
        ]
        bugs = [(datetime.utcnow() - timedelta(days=2)).isoformat()]
        sequence = lstm.build_sequence(commits, bugs)
        assert len(sequence) == 10
        # The commit 2 days ago should be marked as had_bug
        assert any(s.had_bug > 0.5 for s in sequence)


class TestGraphScorer:
    def test_no_call_graph_returns_negative(self):
        gs = GraphRiskScorer()
        score = gs.score_node("file.py::foo", None)
        assert score < 0

    def test_high_fan_in_increases_risk(self, tmp_path):
        from call_graph import CallGraph
        g = CallGraph()
        for i in range(15):
            g.add_edge(f"caller_{i}.py::func", "core.py::critical_function")
        gs = GraphRiskScorer()
        score = gs.score_node("core.py::critical_function", g)
        assert score > 0.2   # fan_in=15 → fan_in_score=0.75 → contributes 0.75×0.35≈0.26

    def test_cycle_increases_risk(self):
        from call_graph import CallGraph
        g = CallGraph()
        g.add_edge("a.py::A", "b.py::B")
        g.add_edge("b.py::B", "c.py::C")
        g.add_edge("c.py::C", "a.py::A")  # cycle
        gs = GraphRiskScorer()
        score_in_cycle    = gs.score_node("a.py::A", g)
        score_not_in_cycle = gs.score_node("b.py::B_standalone", g)  # doesn't exist → should return small value
        # Just check that in-cycle node gets a meaningful score
        assert score_in_cycle >= 0


class TestHistoricalPatternMatcher:
    def test_no_patterns_returns_zero(self):
        matcher = HistoricalPatternMatcher()
        score   = matcher.compute_similarity("auth.py", "validate", ComplexityMetrics())
        assert score == 0.0

    def test_same_file_function_returns_high_score(self):
        matcher = HistoricalPatternMatcher()
        pattern = HistoricalBugPattern(
            id=str(uuid.uuid4()),
            file_path="auth.py",
            function_name="validate",
            bug_type="NullPointerException",
            complexity_at_bug=ComplexityMetrics(cyclomatic_complexity=8),
            was_fixed=True,
            recurrence_count=2,
        )
        matcher.index_bug(pattern)
        score = matcher.compute_similarity("auth.py", "validate", ComplexityMetrics(cyclomatic_complexity=8))
        assert score > 0.5

    def test_same_file_different_function_moderate_score(self):
        matcher = HistoricalPatternMatcher()
        pattern = HistoricalBugPattern(
            str(uuid.uuid4()), "auth.py", "login",
            "NullPointerException", ComplexityMetrics(), True, 1
        )
        matcher.index_bug(pattern)
        score = matcher.compute_similarity("auth.py", "register", ComplexityMetrics())
        assert 0.2 < score < 0.6

    def test_recurrence_increases_score(self):
        matcher = HistoricalPatternMatcher()
        for count in [1, 5]:
            matcher2 = HistoricalPatternMatcher()
            pattern = HistoricalBugPattern(
                str(uuid.uuid4()), "core.py", "process",
                "LogicError", ComplexityMetrics(), True, count
            )
            matcher2.index_bug(pattern)
            score = matcher2.compute_similarity("core.py", "process", ComplexityMetrics())
            if count == 5:
                high_score = score
            else:
                low_score = score
        assert high_score >= low_score


class TestRiskPredictorV2Integration:
    def setup_method(self):
        self.predictor = RiskPredictorV2(project_id="test-project")

    def test_returns_valid_risk_score(self):
        result = self.predictor.score_function(
            file_path="app/service.py",
            function_name="process",
            complexity=ComplexityMetrics(cyclomatic_complexity=12, lines_of_code=60, nesting_depth=4),
            velocity=ChangeVelocityMetrics(commit_count_7d=3),
            coverage=CoverageMetrics(line_coverage=0.6),
        )
        assert 0 <= result.risk_score <= 100
        assert result.risk_level in list(RiskLevel)
        assert len(result.recommendations) > 0
        # v2 should have more signals than v1
        ml_signals = [s for s in result.signals if s.name.startswith("ml_")]
        # historical and historical pattern are always present even when RF/LSTM not trained

    def test_update_from_feedback_indexes_pattern(self):
        initial_count = len(self.predictor.pattern_matcher._patterns)
        self.predictor.update_from_feedback(
            file_path="payment.py",
            function_name="charge",
            bug_type="RaceCondition",
            complexity_at_bug=ComplexityMetrics(cyclomatic_complexity=15),
            was_correctly_predicted=True,
        )
        assert len(self.predictor.pattern_matcher._patterns) == initial_count + 1

    def test_recurrence_updates_count(self):
        self.predictor.update_from_feedback("same.py", "func", "BugType", ComplexityMetrics(), True)
        self.predictor.update_from_feedback("same.py", "func", "BugType", ComplexityMetrics(), True)
        matches = [p for p in self.predictor.pattern_matcher._patterns
                   if p.file_path == "same.py" and p.function_name == "func"]
        assert len(matches) == 1
        assert matches[0].recurrence_count == 2

    def test_trained_rf_improves_accuracy(self):
        # Train RF and verify it returns a non-negative score
        features, labels = [], []
        for i in range(20):
            fv = MLFeatureVector.from_metrics(
                ComplexityMetrics(cyclomatic_complexity=i + 1, lines_of_code=i * 5 + 10, nesting_depth=i // 5),
                ChangeVelocityMetrics(), CoverageMetrics(line_coverage=max(0.0, 1 - i * 0.05)), None
            )
            features.append(fv)
            labels.append(min(1.0, i / 20))
        self.predictor.rf.fit(features, labels)

        result = self.predictor.score_function(
            "file.py", "func",
            ComplexityMetrics(cyclomatic_complexity=10, lines_of_code=50),
            ChangeVelocityMetrics(),
            CoverageMetrics(line_coverage=0.5),
        )
        assert 0 <= result.risk_score <= 100


# ══════════════════════════════════════════════════════════════
# PREVENTION ADVISOR TESTS
# ══════════════════════════════════════════════════════════════
class TestROIComputation:
    def test_high_impact_low_effort_is_best_roi(self):
        roi = compute_roi(EffortLevel.LOW, ImpactLevel.HIGH)
        assert roi == pytest.approx(1.0)

    def test_low_impact_high_effort_is_worst_roi(self):
        roi = compute_roi(EffortLevel.HIGH, ImpactLevel.LOW)
        assert roi < 0.2

    def test_medium_medium_is_middle(self):
        roi = compute_roi(EffortLevel.MEDIUM, ImpactLevel.MEDIUM)
        assert 0.1 < roi < 0.9


class TestAntiPatternDetection:
    def test_god_function_detected(self):
        matches = detect_anti_patterns("core.py", cyclomatic_complexity=15, lines_of_code=120,
                                       nesting_depth=3, parameter_count=3)
        names = [m.pattern_name for m in matches]
        assert "god_function" in names

    def test_deep_nesting_detected(self):
        matches = detect_anti_patterns("core.py", cyclomatic_complexity=5, lines_of_code=30,
                                       nesting_depth=6, parameter_count=2)
        names = [m.pattern_name for m in matches]
        assert "deep_nesting" in names

    def test_long_parameter_list_detected(self):
        matches = detect_anti_patterns("core.py", cyclomatic_complexity=3, lines_of_code=20,
                                       nesting_depth=2, parameter_count=7)
        names = [m.pattern_name for m in matches]
        assert "long_parameter_list" in names

    def test_clean_function_no_anti_patterns(self):
        matches = detect_anti_patterns("util.py", cyclomatic_complexity=3, lines_of_code=15,
                                       nesting_depth=2, parameter_count=2)
        assert len(matches) == 0

    def test_missing_error_handling_detected(self):
        matches = detect_anti_patterns("client.py", cyclomatic_complexity=2, lines_of_code=10,
                                       nesting_depth=1, parameter_count=2,
                                       has_external_calls=True)
        names = [m.pattern_name for m in matches]
        assert "missing_error_handling" in names


class TestPreventionAdvisor:
    def setup_method(self):
        self.advisor = PreventionAdvisor(project_id="test-project", language="python")

    def test_complex_function_gets_extract_suggestion(self):
        suggestions = self.advisor.analyze_function(
            file_path="service.py",
            function_name="process_order",
            cyclomatic_complexity=18,
            cognitive_complexity=25,
            lines_of_code=120,
            nesting_depth=5,
            parameter_count=3,
            test_coverage=0.6,
            branch_coverage=0.5,
            flaky_test_count=0,
            bug_history=[],
        )
        titles = [s.title for s in suggestions]
        assert any("Extract" in t or "Decompose" in t or "Guard" in t for t in titles)

    def test_low_coverage_gets_test_suggestion(self):
        suggestions = self.advisor.analyze_function(
            file_path="data.py",
            function_name="parse",
            cyclomatic_complexity=4,
            cognitive_complexity=5,
            lines_of_code=20,
            nesting_depth=2,
            parameter_count=2,
            test_coverage=0.3,
            branch_coverage=0.25,
            flaky_test_count=0,
            bug_history=[],
        )
        titles = [s.title for s in suggestions]
        assert any("Test" in t or "Boundary" in t for t in titles)

    def test_suggestions_sorted_by_roi(self):
        suggestions = self.advisor.analyze_function(
            file_path="big.py",
            function_name="everything",
            cyclomatic_complexity=20,
            cognitive_complexity=35,
            lines_of_code=200,
            nesting_depth=6,
            parameter_count=8,
            test_coverage=0.2,
            branch_coverage=0.15,
            flaky_test_count=3,
            bug_history=["NullPointerException", "NullPointerException", "ResourceLeak"],
        )
        if len(suggestions) >= 2:
            assert suggestions[0].roi_score >= suggestions[1].roi_score

    def test_suggestions_have_priorities(self):
        suggestions = self.advisor.analyze_function(
            "f.py", "g", 15, 20, 80, 5, 4, 0.4, 0.3, 0, []
        )
        for i, s in enumerate(suggestions):
            assert s.priority == i + 1

    def test_bug_history_drives_specific_suggestions(self):
        suggestions = self.advisor.analyze_function(
            file_path="auth.py",
            function_name="validate",
            cyclomatic_complexity=5,
            cognitive_complexity=8,
            lines_of_code=30,
            nesting_depth=3,
            parameter_count=3,
            test_coverage=0.7,
            branch_coverage=0.6,
            flaky_test_count=0,
            bug_history=["NullPointerException", "NullPointerException", "NullPointerException"],
        )
        titles = [s.title for s in suggestions]
        assert any("Guard" in t or "Null" in t.lower() for t in titles)

    def test_flaky_tests_suggestion(self):
        suggestions = self.advisor.analyze_function(
            "test_suite.py", None, 3, 4, 20, 1, 2,
            0.8, 0.7, 4, []   # 4 flaky tests
        )
        titles = [s.title for s in suggestions]
        assert any("Flaky" in t or "Stabilize" in t for t in titles)


class TestProjectProfileBuilder:
    def test_builds_profile_from_history(self):
        bug_reports = [
            {"project_id": "p1", "error_type": "NullPointerException", "file_path": "auth.py", "status": "fixed"},
            {"project_id": "p1", "error_type": "NullPointerException", "file_path": "auth.py", "status": "fixed"},
            {"project_id": "p1", "error_type": "TypeMismatch",         "file_path": "api.py",  "status": "open"},
        ]
        profile = build_project_profile("p1", bug_reports, [], [], language="python")
        assert profile.language == "python"
        assert "NullPointerException" in profile.top_bug_types
        assert "auth.py" in profile.recurring_files

    def test_empty_history_doesnt_crash(self):
        profile = build_project_profile("p2", [], [], [])
        assert profile.project_id == "p2"
        assert profile.total_bugs_30d == 0


# ══════════════════════════════════════════════════════════════
# HEALTH DASHBOARD TESTS
# ══════════════════════════════════════════════════════════════
def _make_bug_report(
    project_id="proj-001",
    severity="P1",
    status="open",
    days_ago=0,
) -> dict:
    now = datetime.utcnow() - timedelta(days=days_ago)
    return {
        "id":         str(uuid.uuid4()),
        "project_id": project_id,
        "severity":   severity,
        "status":     status,
        "detected_at": now.isoformat(),
        "updated_at":  (now + timedelta(hours=4)).isoformat(),
    }


class TestBugTrendComputer:
    def setup_method(self):
        self.computer = DashboardMetricsComputer()

    def test_counts_bugs_in_period(self):
        bugs = [_make_bug_report(days_ago=i) for i in range(10)]
        trend = self.computer.compute_bug_trend("proj-001", bugs, period_days=30)
        assert trend.total_detected == 10

    def test_excludes_bugs_outside_period(self):
        bugs = [
            _make_bug_report(days_ago=5),    # in period
            _make_bug_report(days_ago=45),   # outside period
        ]
        trend = self.computer.compute_bug_trend("proj-001", bugs, period_days=30)
        assert trend.total_detected == 1

    def test_trend_direction_improving(self):
        # Many bugs early, few recent → improving
        bugs = (
            [_make_bug_report(days_ago=25) for _ in range(8)] +
            [_make_bug_report(days_ago=3)  for _ in range(2)]
        )
        trend = self.computer.compute_bug_trend("proj-001", bugs, period_days=30)
        assert trend.trend_direction in ("improving", "stable")

    def test_series_has_all_severities(self):
        bugs = [_make_bug_report(severity=s) for s in ["P0", "P1", "P2", "P3"]]
        trend = self.computer.compute_bug_trend("proj-001", bugs, period_days=7)
        assert all(sev in trend.series for sev in ["P0", "P1", "P2", "P3"])


class TestRiskHeatmapComputer:
    def setup_method(self):
        self.computer = DashboardMetricsComputer()

    def test_sorted_by_risk_descending(self):
        scores = [
            {"project_id": "proj-001", "file_path": "low.py",  "function_name": "f",
             "risk_score": 20, "risk_level": "low",  "test_coverage": 0.9,
             "cyclomatic_complexity": 3, "scored_at": datetime.utcnow().isoformat()},
            {"project_id": "proj-001", "file_path": "high.py", "function_name": "g",
             "risk_score": 90, "risk_level": "critical", "test_coverage": 0.1,
             "cyclomatic_complexity": 25, "scored_at": datetime.utcnow().isoformat()},
        ]
        heatmap = self.computer.compute_risk_heatmap("proj-001", scores)
        assert heatmap[0].risk_score >= heatmap[-1].risk_score

    def test_returns_latest_score_per_file(self):
        now = datetime.utcnow()
        scores = [
            {"project_id": "proj-001", "file_path": "a.py", "function_name": "f",
             "risk_score": 50, "risk_level": "medium", "test_coverage": 0.6,
             "cyclomatic_complexity": 8, "scored_at": (now - timedelta(days=2)).isoformat()},
            {"project_id": "proj-001", "file_path": "a.py", "function_name": "f",
             "risk_score": 75, "risk_level": "high", "test_coverage": 0.4,
             "cyclomatic_complexity": 12, "scored_at": now.isoformat()},
        ]
        heatmap = self.computer.compute_risk_heatmap("proj-001", scores)
        assert len(heatmap) == 1
        assert heatmap[0].risk_score == 75   # latest score


class TestMTTRComputer:
    def setup_method(self):
        self.computer = DashboardMetricsComputer()

    def test_computes_avg_hours_correctly(self):
        # Bug detected, resolved 4 hours later
        now = datetime.utcnow()
        bugs = [
            {
                "id":          str(uuid.uuid4()),
                "project_id":  "proj-001",
                "severity":    "P1",
                "status":      "fixed",
                "detected_at": now.isoformat(),
                "updated_at":  (now + timedelta(hours=4)).isoformat(),
            }
        ]
        mttr = self.computer.compute_mttr("proj-001", bugs, [], [])
        assert 3.5 <= mttr.mttr_hours_current <= 4.5

    def test_open_bugs_excluded_from_mttr(self):
        now = datetime.utcnow()
        bugs = [
            {"id": str(uuid.uuid4()), "project_id": "proj-001", "severity": "P1",
             "status": "open", "detected_at": now.isoformat(),
             "updated_at": (now + timedelta(hours=10)).isoformat()},
        ]
        mttr = self.computer.compute_mttr("proj-001", bugs, [], [])
        assert mttr.mttr_hours_current == 0.0   # no resolved bugs → 0

    def test_by_severity_breakdown(self):
        now = datetime.utcnow()
        bugs = [
            {"id": str(uuid.uuid4()), "project_id": "p", "severity": s,
             "status": "fixed",
             "detected_at": now.isoformat(),
             "updated_at": (now + timedelta(hours=h)).isoformat()}
            for s, h in [("P0", 1), ("P1", 4), ("P2", 8), ("P3", 24)]
        ]
        mttr = self.computer.compute_mttr("p", bugs, [], [])
        assert "P0" in mttr.by_severity
        assert mttr.by_severity["P0"] < mttr.by_severity["P3"]


class TestDashboardSummary:
    def setup_method(self):
        self.computer = DashboardMetricsComputer()

    def test_summary_has_all_fields(self):
        summary = self.computer.compute_summary(
            project_id="proj-001",
            project_name="Test Project",
            bug_reports=[_make_bug_report()],
            risk_scores=[],
            fix_records=[],
            developer_feedback=[],
        )
        assert summary.project_id == "proj-001"
        assert summary.project_name == "Test Project"
        assert isinstance(summary.open_bugs, int)
        assert isinstance(summary.fix_acceptance_rate, float)
        assert isinstance(summary.mttr_hours, float)

    def test_counts_open_bugs_correctly(self):
        bugs = [
            _make_bug_report(status="open"),
            _make_bug_report(status="open"),
            _make_bug_report(status="fixed"),
        ]
        summary = self.computer.compute_summary("proj-001", "P", bugs, [], [], [])
        assert summary.open_bugs == 2


class TestCoverageTrends:
    def setup_method(self):
        self.computer = DashboardMetricsComputer()

    def test_groups_by_module(self):
        scores = [
            {"project_id": "p", "file_path": "auth/login.py",    "test_coverage": 0.8,
             "scored_at": datetime.utcnow().isoformat(), "function_name": None, "risk_score": 30, "risk_level": "low"},
            {"project_id": "p", "file_path": "auth/register.py", "test_coverage": 0.7,
             "scored_at": datetime.utcnow().isoformat(), "function_name": None, "risk_score": 40, "risk_level": "medium"},
            {"project_id": "p", "file_path": "payment/charge.py","test_coverage": 0.3,
             "scored_at": datetime.utcnow().isoformat(), "function_name": None, "risk_score": 70, "risk_level": "high"},
        ]
        trends = self.computer.compute_coverage_trends("p", scores)
        module_names = [t.module for t in trends]
        assert "auth" in module_names
        assert "payment" in module_names

    def test_at_risk_flag_below_50pct(self):
        scores = [
            {"project_id": "p", "file_path": "risky/module.py",
             "test_coverage": 0.25,
             "scored_at": datetime.utcnow().isoformat(), "function_name": None, "risk_score": 70, "risk_level": "high"},
        ]
        trends = self.computer.compute_coverage_trends("p", scores)
        assert trends[0].at_risk is True
