import pandas as pd
import pytest

from execution_allocation.cli import main


def test_generate_then_solve(tmp_path):
    main(["generate", "--scenarios", "2", "--executions", "12", "--out", str(tmp_path)])
    out = tmp_path / "out"
    main(
        ["solve", "--executions", str(tmp_path / "executions.csv")]
        + ["--funds", str(tmp_path / "funds.csv"), "--out", str(out)]
        + ["--population", "8", "--generations", "3"]
    )
    funds = pd.read_csv(tmp_path / "funds.csv").set_index("fund")["quantity"]
    executions = pd.read_csv(tmp_path / "executions.csv")
    allocations = pd.read_csv(out / "allocations.csv")
    for scenario_id, group in allocations.groupby("scenario_id"):
        assert group.groupby("fund")["quantity"].sum().to_dict() == funds.to_dict()
        expected = executions[
            (executions["scenario_id"] == scenario_id) & (executions["quantity"] > 0)
        ].set_index("execution_id")["quantity"]
        assert group.groupby("execution_id")["quantity"].sum().to_dict() == expected.to_dict()
    assert pd.read_csv(out / "summary.csv")["scenario_id"].tolist() == [1, 2]


def test_bad_input_gives_a_clear_error(tmp_path, capsys):
    (tmp_path / "funds.csv").write_text("fund,quantity\nA,5\n")
    (tmp_path / "executions.csv").write_text(
        "scenario_id,execution_id,quantity,price\n7,1,4,10.0\n"
    )
    with pytest.raises(SystemExit):
        main(
            ["solve", "--executions", str(tmp_path / "executions.csv")]
            + ["--funds", str(tmp_path / "funds.csv"), "--out", str(tmp_path / "out")]
        )
    assert "scenario 7: executed quantity (4) differs" in capsys.readouterr().err
