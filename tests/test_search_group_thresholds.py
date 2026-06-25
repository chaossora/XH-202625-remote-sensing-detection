from src.search_group_thresholds import rank_rows, threshold_combinations


def test_threshold_combinations_returns_cartesian_product():
    combos = threshold_combinations(
        ship_thresholds=[0.1, 0.2],
        aircraft_thresholds=[0.3],
        vehicle_thresholds=[0.001, 0.01],
    )

    assert combos == [
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.01},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.01},
    ]


def test_rank_rows_prefers_low_fdr_above_recall_floor():
    rows = [
        {"overall_recall": 0.95, "overall_fdr": 0.40},
        {"overall_recall": 0.89, "overall_fdr": 0.05},
        {"overall_recall": 0.91, "overall_fdr": 0.20},
    ]

    ranked = rank_rows(rows, minimum_recall=0.90)

    assert ranked[0]["overall_recall"] == 0.91
    assert ranked[0]["overall_fdr"] == 0.20
    assert ranked[1]["overall_recall"] == 0.95
    assert ranked[2]["overall_recall"] == 0.89
