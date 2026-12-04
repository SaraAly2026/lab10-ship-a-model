from stationwatch.tracking import get_best_run, load_runs, log_run


def test_tracking_and_best_run(tmp_path):
    run1 = {
        "config": {"model_type": "logistic"},
        "validation_metrics": {"f2": 0.78},
    }

    run2 = {
        "config": {"model_type": "forest"},
        "validation_metrics": {"f2": 0.77},
    }

    log_run(run1, tmp_path)
    log_run(run2, tmp_path)

    runs = load_runs(tmp_path)

    assert len(runs) == 2
    assert runs == [run1, run2]

    best_run = get_best_run(runs)

    assert best_run == run1
