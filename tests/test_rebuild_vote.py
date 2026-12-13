from competition.analysis.rebuild_vote import flags_for


def test_only_second_reconstructed_and_two_distinct_masses():
    items = ["CCOC", "OCCC"]
    assert flags_for(items, {"CCCO": [31, 31]}, 0.1) == (True, False)
    assert flags_for(items, {"CCCO": [31, 45]}, 0.1) == (True, True)
    assert flags_for(items, {"CCCO": [31, 45], "CCOC": [35]}, 0.1) == (False, False)


def test_no_evidence_or_high_library_match():
    items = ["CCOC", "OCCC"]
    assert flags_for(items, {"CCCO": [31, 45]}, 0.80) == (False, False)
    assert flags_for(items, {}, 0.1) == (False, False)
    assert flags_for(items[:1], {}, 0.1) == (False, False)
