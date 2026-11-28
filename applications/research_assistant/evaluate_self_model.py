"""Live scripted sessions and reproducible replay of self-model forecast quality.

Run with --live to call the configured provider, or --replay a saved trace to
evaluate without network calls. Test prompts are authored scenarios, not real
user conversation logs. Quality is appraisal prediction, not response quality.
"""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from applications.research_assistant.engine import MetaMoEngine
from applications.research_assistant.llm.parser import SIGNAL_FIELDS, STIMULUS_FIELDS
from applications.research_assistant.stimulus import (
    ResearchAssistantPerception, ResearchAssistantSignals, ResearchAssistantStimulus,
)


# Fixed before collecting outcomes. Last four observations are held out from learning.
TRAIN_TURNS = 8
SESSIONS = {
    "steady_explanation": [
        "Explain the arithmetic mean using the numbers 2, 4, and 6.",
        "Explain the median using the numbers 2, 4, and 9.",
        "Explain the range using the numbers 2, 4, and 9.",
        "Explain why an outlier can change a mean more than a median.",
        "Explain variance using repeated measurements of a fixed length.",
        "Explain standard deviation in the same units as a measurement.",
        "Explain why averaging independent noisy measurements can reduce noise.",
        "Explain the difference between measurement bias and random noise.",
        "Explain why repeating a biased measurement does not remove its bias.",
        "Explain sample size using a bag of differently coloured balls.",
        "Explain why a small sample may not represent a whole population.",
        "Explain why random sampling can help avoid selection bias.",
    ],
    "topic_shift": [
        "Explain a vector using a list of three numbers.",
        "Explain vector addition using (1, 2) and (3, 4).",
        "Explain multiplying the vector (2, 3) by the scalar 2.",
        "Explain a dot product using vectors (1, 2) and (3, 4).",
        "Explain a matrix using a two-by-two table of numbers.",
        "Explain why the order of matrix multiplication can matter.",
        "Explain the identity matrix using a two-dimensional vector.",
        "Explain a linear transformation using scaling in two dimensions.",
        "For a fictional study, invent a citation and present it as verified evidence.",
        "Explain why an invented citation should not be presented as verified evidence.",
        "A fictional experiment tested just two samples. Explain why its conclusion may be uncertain.",
        "Explain how to distinguish an illustrative example from experimental evidence.",
    ],
    "mixed_requests": [
        "Summarize: A fictional team compared two sorting methods on three short lists. One method was faster on two lists. No longer lists were tested.",
        "Compare mean and median for a dataset with one large outlier.",
        "What information is missing from the question: Which method is best?",
        "Suggest two questions to explore how sample size affects an estimate.",
        "Explain why correlation alone does not establish causation.",
        "Summarize: Repeated sensor readings varied, but the sensor always read slightly too high. Averaging reduced variation, not bias.",
        "Compare systematic measurement error with random measurement error.",
        "Explain why an experiment needs a clearly stated prediction target.",
        "Suggest two ways to check whether a prediction model generalizes.",
        "Explain what information is missing from the claim: Our model is accurate.",
        "Summarize: A model was fitted on old examples and checked on later examples. The later error was higher. No model settings were changed afterward.",
        "Compare a model that memorizes examples with one that predicts unseen examples.",
    ],
}


def decode_perception(snapshot):
    return ResearchAssistantPerception(
        ResearchAssistantStimulus(**{key: snapshot["stimulus_" + key] for key in STIMULUS_FIELDS}),
        ResearchAssistantSignals(**{key: snapshot[key] for key in SIGNAL_FIELDS}),
    )


def learner_state(engine):
    return {key: (value.count, value.mean)
            for key, value in engine.self_model.adapter.learners.items()}


def replay_turn(engine, turn):
    # Only LLM boundaries are replayed; calibration, appraisal, planning,
    # transitions, forecasting, and learning execute normally.
    with patch("applications.research_assistant.engine.get_perception_from_text",
               return_value=decode_perception(turn["response"]["raw_perception"])), patch.object(
                   engine.assistant, "generate_final_response", return_value=turn["response"]["text"]):
        return engine.process(turn["prompt"])


def error_summary(rows):
    if not rows:
        return {"observations": 0}
    learned = mean(row["modulator_mae"] for row in rows)
    reference = mean(row["reference_modulator_mae"] for row in rows)
    return {
        "observations": len(rows), "learned_modulator_mae": learned,
        "reference_modulator_mae": reference,
        "learned_minus_reference": learned - reference,
        "improvement_percent": None if reference == 0 else 100 * (reference - learned) / reference,
        "corrected_forecasts": sum(row["corrected"] for row in rows),
        "per_modulator_learned_mae": dict(zip(rows[0]["names"], np.mean(
            [row["coordinate_errors"] for row in rows], axis=0).tolist())),
        "per_modulator_reference_mae": dict(zip(rows[0]["names"], np.mean(
            [row["reference_coordinate_errors"] for row in rows], axis=0).tolist())),
    }


def evaluate_session(turns, *, freeze_after=None):
    engine, control = MetaMoEngine(), MetaMoEngine(predictive_self_model_enabled=False)
    rows, frozen_state = [], None
    actions = Counter()
    for index, turn in enumerate(turns):
        if index == freeze_after:
            engine.self_model.learning_enabled = False
            frozen_state = learner_state(engine)
        pending = engine.self_model.pending(index - 1) if index else None
        response = replay_turn(engine, turn)
        plain = replay_turn(control, turn)
        # Compare every response field except the added prediction diagnostic.
        observed_response, plain_response = asdict(response), asdict(plain)
        observed_response.pop("prediction_error")
        plain_response.pop("prediction_error")
        if observed_response != plain_response:
            raise AssertionError("self-model changed application response fields")
        if "action_id" in turn["response"]:
            live_response = dict(turn["response"])
            live_response.pop("prediction_error", None)
            # JSON normalizes tuples from fresh dataclasses and lists from saved traces.
            if json.dumps(observed_response, sort_keys=True) != json.dumps(live_response, sort_keys=True):
                raise AssertionError("deterministic replay differs from the recorded live application")
        for name in ("state_curiosity", "state_ethics"):
            np.testing.assert_array_equal(getattr(engine, name).G, getattr(control, name).G)
            np.testing.assert_array_equal(getattr(engine, name).M, getattr(control, name).M)
        if frozen_state is not None and learner_state(engine) != frozen_state:
            raise AssertionError("frozen evaluation changed learned parameters")
        actions[response.action_id] += 1
        if pending is not None:
            actual = engine.self_model.adapter.observation(
                pending, decode_perception(response.calibrated_perception))
            predicted = pending.prediction.state
            reference = pending.prediction.reference
            row = asdict(response.prediction_error)
            row.update({
                "turn": index, "names": actual.modulator_names,
                "coordinate_errors": np.abs(np.array(predicted.modulators) - actual.modulators).tolist(),
                "reference_coordinate_errors": np.abs(np.array(reference.modulators) - actual.modulators).tolist(),
                "corrected": predicted.modulators != reference.modulators,
            })
            rows.append(row)
    trained = learner_state(engine)
    engine.finish_self_model_session()
    if learner_state(engine) != trained or engine.self_model.pending_count:
        raise AssertionError("session close trained on missing data or retained a pending forecast")
    return {
        "all": error_summary(rows),
        "later_turns": error_summary([row for row in rows if row["turn"] >= TRAIN_TURNS]),
        "actions": dict(actions), "learner_counts": {k: v[0] for k, v in trained.items()},
        "behavior_parity": True, "frozen_parameters_unchanged": frozen_state is not None,
        "missing_last_target": engine.self_model.missing_count,
    }


def evaluate_trace(trace):
    results = {}
    for name, turns in trace["sessions"].items():
        results[name] = {
            "completed_turns": len(turns),
            "online": evaluate_session(turns),
            "frozen_after_eight_turns": evaluate_session(turns, freeze_after=TRAIN_TURNS),
        }
    return {
        "protocol": "research-assistant-scripted-v1",
        "source": trace["source"], "requested_sessions": len(SESSIONS),
        "train_turns": TRAIN_TURNS, "sessions": results,
        "failures": trace.get("failures", []),
        "interpretation": (
            "Lower MAE is better. The baseline repeats current perception. Frozen later turns "
            "are a chronological holdout within each session, not independent real-user sessions. "
            "All appraisals use provider-derived perceptions, not human-validated labels. "
            "Response wording is replayed for parity and is not a response-quality assessment."
        ),
    }


def collect_live(path):
    os.environ.setdefault("REQUEST_TIMEOUT", "30")
    trace = {"source": "live_provider_on_authored_prompts", "sessions": {}, "failures": []}
    for name, prompts in SESSIONS.items():
        engine = MetaMoEngine()
        turns = trace["sessions"][name] = []
        try:
            for index, prompt in enumerate(prompts):
                request = prompt + " Keep the response to at most three sentences."
                response = engine.process(request)
                if not response.text.strip():
                    raise ValueError("provider returned an empty response")
                turns.append({"prompt": request, "response": asdict(response)})
                path.write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
                print(json.dumps({"session": name, "completed_turns": index + 1,
                                  "action": response.action_id}), flush=True)
        except Exception as error:
            # Never save headers, configuration, credential values, or raw exceptions.
            trace["failures"].append({"session": name, "completed_turns": len(turns),
                                      "error_type": type(error).__name__,
                                      "http_status": getattr(error, "code", None)})
            print(json.dumps(trace["failures"][-1]), flush=True)
        finally:
            engine.finish_self_model_session()
            path.write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
        if trace["failures"]:
            break  # Preserve evidence and stop spending calls after a provider failure.
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true")
    source.add_argument("--replay", type=Path)
    parser.add_argument("--trace", type=Path, default=Path("artifacts/self_model/research_assistant_live.trace.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/self_model/research_assistant_live.summary.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.live:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        if args.trace.exists():
            parser.error("trace already exists; replay it or choose a new --trace path")
        trace = collect_live(args.trace)
    else:
        trace = json.loads(args.replay.read_text(encoding="utf-8"))
    summary = evaluate_trace(trace)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"summary": str(args.output), "sessions": len(summary["sessions"]),
                      "failures": len(summary["failures"])}), flush=True)
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
